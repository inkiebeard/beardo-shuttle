//! Unlocking a page with a passkey.
//!
//! `access` decides who may use the page at all. Changing settings, removing
//! things and letting tools run unasked take more: proof that the owner is
//! there now, from the phone's fingerprint, face or PIN check.
//!
//! Unlocking gives that one page a token, good for half an hour at most. It
//! ends sooner if the page says it went out of sight (as it does when the
//! screen locks) or is no longer heard from, so it never relies on the page
//! managing to say goodbye.
//!
//! A passkey is added with a code shown only on this machine, so holding an
//! unlocked phone isn't enough to add one.

use super::access::same;
use crate::config::data_dir;
use anyhow::{bail, Context, Result};
use base64::engine::general_purpose::URL_SAFE_NO_PAD as B64;
use base64::Engine;
use ring::rand::{SecureRandom, SystemRandom};
use ring::{digest, signature};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// How long an unlock lasts at most.
pub const UNLOCKED: Duration = Duration::from_secs(30 * 60);
/// How long the page may go unheard; it calls in every 5 seconds.
const SILENCE: Duration = Duration::from_secs(20);
const CHALLENGE: Duration = Duration::from_secs(2 * 60);
const CODE: Duration = Duration::from_secs(5 * 60);
/// With this many guesses at each code and this long between codes, trying
/// every code would take years.
const GUESSES: u32 = 5;
const BETWEEN_CODES: Duration = Duration::from_secs(10);

#[derive(Serialize, Deserialize, Clone)]
struct Passkey {
    id: String,
    /// The uncompressed P-256 point.
    public_key: String,
    /// The host name it was made for; browsers offer it nowhere else.
    host: String,
    /// Uses so far by the device's count, where it keeps one.
    count: u32,
}

#[derive(Default)]
struct State {
    challenge: Option<(String, Instant)>,
    code: Option<Code>,
    unlock: Option<Unlock>,
}

struct Code {
    code: String,
    made: Instant,
    guesses: u32,
}

struct Unlock {
    token: String,
    since: Instant,
    heard: Instant,
    /// Tools run without asking.
    auto: bool,
}

impl State {
    /// The unlock `token` holds, if it is still good.
    fn unlocked(&mut self, token: &str, now: Instant) -> Option<&mut Unlock> {
        let over = |u: &Unlock| now - u.since >= UNLOCKED || now - u.heard >= SILENCE;
        if self.unlock.as_ref().is_some_and(over) {
            self.unlock = None;
        }
        self.unlock.as_mut().filter(|u| same(&u.token, token))
    }
}

/// What the browser hands back, each part base64url.
#[derive(Deserialize)]
pub struct Response {
    #[serde(default)]
    id: String,
    client: String,
    auth: String,
    #[serde(default)]
    signature: String,
}

pub struct Passkeys {
    file: PathBuf,
    state: Mutex<State>,
}

impl Passkeys {
    pub fn new() -> Self {
        Self::at(data_dir().join("passkeys.json"))
    }

    pub fn at(file: PathBuf) -> Self {
        Self { file, state: Default::default() }
    }

    fn load(&self) -> Result<Vec<Passkey>> {
        if !self.file.exists() {
            return Ok(vec![]);
        }
        let raw = std::fs::read(&self.file).with_context(|| format!("reading {}", self.file.display()))?;
        serde_json::from_slice(&raw).with_context(|| format!("parsing {}", self.file.display()))
    }

    fn save(&self, keys: &[Passkey]) -> Result<()> {
        if let Some(dir) = self.file.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let tmp = self.file.with_extension("json.tmp");
        std::fs::write(&tmp, serde_json::to_vec_pretty(keys)?)?;
        std::fs::rename(&tmp, &self.file).with_context(|| format!("writing {}", self.file.display()))
    }

    /// Remove every passkey. Returns how many there were.
    pub fn forget(&self) -> Result<usize> {
        let n = self.load()?.len();
        self.save(&[])?;
        Ok(n)
    }

    /// Start using or adding a passkey: a challenge to sign, and the ids of
    /// the passkeys made for `host`.
    pub fn begin(&self, host: &str) -> Result<(String, Vec<String>)> {
        let challenge = random()?;
        self.state.lock().unwrap().challenge = Some((challenge.clone(), Instant::now()));
        let ids = self.load()?.into_iter().filter(|k| k.host == host).map(|k| k.id).collect();
        Ok((challenge, ids))
    }

    /// A code for adding a passkey, to show on this machine.
    pub fn new_code(&self) -> Result<String> {
        let mut state = self.state.lock().unwrap();
        if state.code.as_ref().is_some_and(|c| c.made.elapsed() < BETWEEN_CODES) {
            bail!("a code was shown a moment ago; wait a few seconds for another");
        }
        let mut bytes = [0; 8];
        SystemRandom::new().fill(&mut bytes).ok().context("no randomness")?;
        let n = u64::from_le_bytes(bytes) % 100_000_000;
        let code = format!("{n:08}");
        state.code = Some(Code { code: code.clone(), made: Instant::now(), guesses: 0 });
        Ok(code)
    }

    /// Add a passkey made in answer to `begin`.
    pub fn add(&self, code: &str, response: &Response, origin: &str, host: &str) -> Result<()> {
        {
            let mut state = self.state.lock().unwrap();
            let known = state.code.as_mut().filter(|c| c.made.elapsed() < CODE && c.guesses < GUESSES);
            let Some(known) = known else { bail!("that code has run out; get another") };
            known.guesses += 1;
            if !same(&known.code, code.trim()) {
                bail!("that isn't the code shown on the computer");
            }
            // Used up, but kept so that `new_code` still paces itself.
            known.guesses = GUESSES;
        }
        self.check_client(response, "webauthn.create", origin)?;
        let auth = decode(&response.auth)?;
        check_auth(&auth, host)?;
        let (id, public_key) = new_credential(&auth)?;
        let mut keys = self.load()?;
        keys.retain(|k| k.id != id);
        keys.push(Passkey { id, public_key: B64.encode(public_key), host: host.into(), count: count(&auth) });
        self.save(&keys)
    }

    /// Unlock with a passkey's answer to `begin`. Returns the page's token.
    /// Any page unlocked before is locked again.
    pub fn unlock(&self, response: &Response, origin: &str, host: &str) -> Result<String> {
        let signed_client = self.check_client(response, "webauthn.get", origin)?;
        let auth = decode(&response.auth)?;
        check_auth(&auth, host)?;
        let mut keys = self.load()?;
        let key = keys.iter_mut().find(|k| k.id == response.id && k.host == host).context("shuttle doesn't know that passkey")?;
        let signed = [&auth[..], digest::digest(&digest::SHA256, &signed_client).as_ref()].concat();
        signature::UnparsedPublicKey::new(&signature::ECDSA_P256_SHA256_ASN1, decode(&key.public_key)?)
            .verify(&signed, &decode(&response.signature)?)
            .ok()
            .context("the passkey's signature is wrong")?;
        // A count that fails to rise means a copied passkey. Those synced
        // between devices keep no count and always say 0.
        let used = count(&auth);
        if (used, key.count) != (0, 0) {
            if used <= key.count {
                bail!("the passkey looks copied; remove it and add it again");
            }
            key.count = used;
            self.save(&keys)?;
        }
        let token = random()?;
        let now = Instant::now();
        self.state.lock().unwrap().unlock = Some(Unlock { token: token.clone(), since: now, heard: now, auto: false });
        Ok(token)
    }

    /// Check what the browser says it was asked, using up the challenge.
    /// Returns the exact bytes it signed over.
    fn check_client(&self, response: &Response, kind: &str, origin: &str) -> Result<Vec<u8>> {
        #[derive(Deserialize)]
        #[serde(rename_all = "camelCase")]
        struct Client {
            r#type: String,
            challenge: String,
            origin: String,
            #[serde(default)]
            cross_origin: bool,
        }
        let Some((challenge, made)) = self.state.lock().unwrap().challenge.take() else {
            bail!("that took too long; try again");
        };
        let raw = decode(&response.client)?;
        let client: Client = serde_json::from_slice(&raw).context("reading the passkey's answer")?;
        if made.elapsed() > CHALLENGE || !same(&client.challenge, &challenge) {
            bail!("that took too long; try again");
        }
        if client.r#type != kind || client.origin != origin || client.cross_origin {
            bail!("the passkey's answer is for something else");
        }
        Ok(raw)
    }

    /// Whether `token` is an unlocked page's.
    pub fn unlocked(&self, token: &str) -> bool {
        self.state.lock().unwrap().unlocked(token, Instant::now()).is_some()
    }

    /// Whether tools the holder of `token` sets off may run without asking.
    pub fn auto(&self, token: &str) -> bool {
        self.state.lock().unwrap().unlocked(token, Instant::now()).is_some_and(|u| u.auto)
    }

    pub fn set_auto(&self, token: &str, on: bool) -> bool {
        self.state.lock().unwrap().unlocked(token, Instant::now()).map(|u| u.auto = on).is_some()
    }

    /// The page is still open and in sight. False once it is locked.
    pub fn heard(&self, token: &str) -> bool {
        let now = Instant::now();
        self.state.lock().unwrap().unlocked(token, now).map(|u| u.heard = now).is_some()
    }

    pub fn lock(&self, token: &str) {
        let mut state = self.state.lock().unwrap();
        if state.unlocked(token, Instant::now()).is_some() {
            state.unlock = None;
        }
    }
}

fn random() -> Result<String> {
    let mut bytes = [0; 32];
    SystemRandom::new().fill(&mut bytes).ok().context("no randomness")?;
    Ok(B64.encode(bytes))
}

fn decode(b64: &str) -> Result<Vec<u8>> {
    B64.decode(b64).context("reading the passkey's answer")
}

/// The device's statement starts with the host's hash (32 bytes), flags
/// (1) and a use count (4).
fn check_auth(auth: &[u8], host: &str) -> Result<()> {
    const PRESENT: u8 = 0x01;
    const VERIFIED: u8 = 0x04;
    if auth.len() < 37 || auth[..32] != *digest::digest(&digest::SHA256, host.as_bytes()).as_ref() {
        bail!("that passkey is for another address");
    }
    // Verified: a fingerprint, face or PIN, not just a tap.
    if auth[32] & (PRESENT | VERIFIED) != PRESENT | VERIFIED {
        bail!("the device didn't check that it's you");
    }
    Ok(())
}

fn count(auth: &[u8]) -> u32 {
    u32::from_be_bytes([auth[33], auth[34], auth[35], auth[36]])
}

/// A new passkey's id and public key, which follow the rest: 16 bytes of
/// device model, the id's length (2), the id, and the key. The key is CBOR,
/// but for the one kind asked for its encoding is fixed, down to each byte
/// around the two coordinates.
fn new_credential(auth: &[u8]) -> Result<(String, Vec<u8>)> {
    const INCLUDED: u8 = 0x40;
    const BEFORE_X: &[u8] = &[0xa5, 0x01, 0x02, 0x03, 0x26, 0x20, 0x01, 0x21, 0x58, 0x20];
    const BEFORE_Y: &[u8] = &[0x22, 0x58, 0x20];
    let parse = || {
        let rest = auth.get(53..).filter(|_| auth[32] & INCLUDED != 0)?;
        let (len, rest) = rest.split_first_chunk::<2>()?;
        let (id, rest) = rest.split_at_checked(u16::from_be_bytes(*len).into())?;
        let (x, rest) = rest.strip_prefix(BEFORE_X)?.split_at_checked(32)?;
        let y = rest.strip_prefix(BEFORE_Y)?.get(..32)?;
        Some((B64.encode(id), [&[0x04], x, y].concat()))
    };
    parse().context("this device makes a kind of passkey shuttle can't use; try your phone's")
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use ring::signature::{EcdsaKeyPair, KeyPair};

    /// A stand-in for a phone's passkey.
    pub struct Device {
        pair: EcdsaKeyPair,
        pub flags: u8,
        pub count: u32,
    }

    impl Device {
        pub fn new() -> Self {
            let (alg, rng) = (&signature::ECDSA_P256_SHA256_ASN1_SIGNING, SystemRandom::new());
            let pkcs8 = EcdsaKeyPair::generate_pkcs8(alg, &rng).unwrap();
            Self { pair: EcdsaKeyPair::from_pkcs8(alg, pkcs8.as_ref(), &rng).unwrap(), flags: 0x05, count: 0 }
        }

        fn auth(&self, host: &str, flags: u8) -> Vec<u8> {
            let hash = digest::digest(&digest::SHA256, host.as_bytes());
            [hash.as_ref(), &[flags], &self.count.to_be_bytes()].concat()
        }

        fn client(kind: &str, challenge: &str, origin: &str) -> Vec<u8> {
            serde_json::json!({ "type": kind, "challenge": challenge, "origin": origin }).to_string().into_bytes()
        }

        pub fn create(&self, challenge: &str, origin: &str, host: &str) -> serde_json::Value {
            let mut auth = self.auth(host, self.flags | 0x40);
            auth.extend([0; 16]);
            auth.extend([0, 4]);
            auth.extend(b"key1");
            let point = self.pair.public_key().as_ref();
            auth.extend([0xa5, 0x01, 0x02, 0x03, 0x26, 0x20, 0x01, 0x21, 0x58, 0x20]);
            auth.extend(&point[1..33]);
            auth.extend([0x22, 0x58, 0x20]);
            auth.extend(&point[33..]);
            let client = Self::client("webauthn.create", challenge, origin);
            serde_json::json!({ "client": B64.encode(client), "auth": B64.encode(auth) })
        }

        pub fn get(&self, challenge: &str, origin: &str, host: &str) -> serde_json::Value {
            let auth = self.auth(host, self.flags);
            let client = Self::client("webauthn.get", challenge, origin);
            let signed = [&auth[..], digest::digest(&digest::SHA256, &client).as_ref()].concat();
            let signature = self.pair.sign(&SystemRandom::new(), &signed).unwrap();
            serde_json::json!({
                "id": B64.encode("key1"), "client": B64.encode(client), "auth": B64.encode(auth), "signature": B64.encode(signature),
            })
        }
    }

    const ORIGIN: &str = "https://pc.ts.net:8717";
    const HOST: &str = "pc.ts.net";

    /// Passkeys kept in a file of the test's own, and one device added.
    fn added(test: &str) -> (Passkeys, Device) {
        let keys = Passkeys::at(data_dir().join(format!("passkeys-{test}.json")));
        keys.forget().unwrap();
        let device = Device::new();
        let code = keys.new_code().unwrap();
        let (challenge, ids) = keys.begin(HOST).unwrap();
        assert!(ids.is_empty());
        keys.add(&code, &parse(device.create(&challenge, ORIGIN, HOST)), ORIGIN, HOST).unwrap();
        (keys, device)
    }

    fn parse(v: serde_json::Value) -> Response {
        serde_json::from_value(v).unwrap()
    }

    #[test]
    fn unlocks_with_the_passkey_that_was_added() {
        let (keys, device) = added("unlock");
        let (challenge, ids) = keys.begin(HOST).unwrap();
        assert_eq!(ids, [B64.encode("key1")]);
        let answer = device.get(&challenge, ORIGIN, HOST);
        let token = keys.unlock(&parse(answer.clone()), ORIGIN, HOST).unwrap();
        assert!(keys.unlocked(&token) && !keys.auto(&token) && !keys.unlocked("other"));
        assert!(keys.set_auto(&token, true) && keys.auto(&token) && !keys.auto("other"));
        // An answer works once.
        assert!(keys.unlock(&parse(answer), ORIGIN, HOST).is_err());
        // Unlocking again leaves the old token, and its switch, behind.
        let (challenge, _) = keys.begin(HOST).unwrap();
        let next = keys.unlock(&parse(device.get(&challenge, ORIGIN, HOST)), ORIGIN, HOST).unwrap();
        assert!(!keys.unlocked(&token) && !keys.auto(&next));
        keys.lock(&token);
        assert!(keys.unlocked(&next));
        keys.lock(&next);
        assert!(!keys.unlocked(&next));
    }

    #[test]
    fn refuses_anything_not_quite_right() {
        let (keys, mut device) = added("refuse");
        let attempt = |answer: &dyn Fn(&str) -> serde_json::Value| {
            let (challenge, _) = keys.begin(HOST).unwrap();
            keys.unlock(&parse(answer(&challenge)), ORIGIN, HOST).is_ok()
        };
        assert!(attempt(&|c| device.get(c, ORIGIN, HOST)));
        assert!(!attempt(&|c| device.get(c, "https://evil.example", HOST)));
        assert!(!attempt(&|c| device.get(c, ORIGIN, "evil.example")));
        assert!(!attempt(&|_| device.get("another challenge", ORIGIN, HOST)));
        assert!(!attempt(&|c| Device::new().get(c, ORIGIN, HOST)), "another device's key");
        assert!(!attempt(&|c| device.create(c, ORIGIN, HOST)));
        device.flags = 0x01;
        assert!(!attempt(&|c| device.get(c, ORIGIN, HOST)), "only tapped");
        device.flags = 0x05;
        // A count has to rise.
        device.count = 5;
        assert!(attempt(&|c| device.get(c, ORIGIN, HOST)));
        assert!(!attempt(&|c| device.get(c, ORIGIN, HOST)));
        assert_eq!(keys.forget().unwrap(), 1);
        device.count = 6;
        assert!(!attempt(&|c| device.get(c, ORIGIN, HOST)), "removed");
    }

    #[test]
    fn adding_takes_the_code_shown_here() {
        let keys = Passkeys::at(data_dir().join("passkeys-code.json"));
        keys.forget().unwrap();
        let device = Device::new();
        let add = |code: &str| {
            let (challenge, _) = keys.begin(HOST).unwrap();
            keys.add(code, &parse(device.create(&challenge, ORIGIN, HOST)), ORIGIN, HOST).is_ok()
        };
        assert!(!add("00000000"), "no code was asked for");
        let code = keys.new_code().unwrap();
        assert!(keys.new_code().is_err(), "too soon for another");
        for _ in 0..GUESSES {
            assert!(!add("wrong"));
        }
        assert!(!add(&code), "out of guesses");
        keys.state.lock().unwrap().code = None;
        let code = keys.new_code().unwrap();
        assert!(add(&code));
        assert!(!add(&code), "works once");
    }

    #[test]
    fn an_unlock_ends_by_itself() {
        let start = Instant::now();
        let at = |secs| start + Duration::from_secs(secs);
        let unlocked = || State {
            unlock: Some(Unlock { token: "t".into(), since: start, heard: start, auto: true }),
            ..Default::default()
        };
        // Not heard from.
        let mut state = unlocked();
        assert!(state.unlocked("t", at(19)).is_some());
        assert!(state.unlocked("t", at(20)).is_none());
        assert!(state.unlocked("t", at(0)).is_none(), "and stays ended");
        // Heard from all along, but half an hour is up.
        let mut state = unlocked();
        for secs in (0..1800).step_by(10) {
            state.unlocked("t", at(secs)).unwrap().heard = at(secs);
        }
        assert!(state.unlocked("t", at(1799)).is_some());
        assert!(state.unlocked("t", at(1800)).is_none());
    }
}
