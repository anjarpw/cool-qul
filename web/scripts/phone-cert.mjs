// HTTPS certificates so a phone on the same Wi-Fi can use the dev server with the microphone.
//
//   node scripts/phone-cert.mjs      (npm run dev:phone runs this first)
//
// 1. Once: a local certificate authority (CA) for this PC:
//      certificates/cool-qul-ca.pem       the CA certificate: install this on the phone, once
//      certificates/cool-qul-ca-key.pem   its private key: never leaves this PC
//    and a copy for the phone to download: public/cool-qul-ca.crt
// 2. Every run: the dev server's certificate, signed by that CA, for localhost and every
//    current IPv4 address of this PC (so it still works when the Wi-Fi gives a new address):
//      certificates/dev-cert.pem, certificates/dev-key.pem
//    It is only made again when the addresses change or it is less than 30 days from expiry.
//
// Only Node's own crypto is used: no packages, works the same on Windows, macOS and Linux.
// iPhone rules followed: SAN names, serverAuth, RSA 2048, SHA-256, at most 397 days.

import crypto from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const WEB = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const DIR = path.join(WEB, "certificates");
const CA_CERT = path.join(DIR, "cool-qul-ca.pem");
const CA_KEY = path.join(DIR, "cool-qul-ca-key.pem");
const CERT = path.join(DIR, "dev-cert.pem");
const KEY = path.join(DIR, "dev-key.pem");
const INFO = path.join(DIR, "dev-cert.json");
const PUBLIC_CA = path.join(WEB, "public", "cool-qul-ca.crt");
const DAY = 86_400_000;

// ---- a little DER (the binary form of certificates) -----------------------

function len(n) {
  if (n < 0x80) return Buffer.from([n]);
  const bytes = [];
  for (let x = n; x > 0; x >>= 8) bytes.unshift(x & 0xff);
  return Buffer.from([0x80 | bytes.length, ...bytes]);
}
const tlv = (tag, ...parts) => {
  const body = Buffer.concat(parts);
  return Buffer.concat([Buffer.from([tag]), len(body.length), body]);
};
const seq = (...p) => tlv(0x30, ...p);
const set = (...p) => tlv(0x31, ...p);
const int = (buf) => tlv(0x02, buf[0] & 0x80 ? Buffer.concat([Buffer.from([0]), buf]) : buf);
const bool = (b) => tlv(0x01, Buffer.from([b ? 0xff : 0]));
const octets = (buf) => tlv(0x04, buf);
const bits = (buf, unused = 0) => tlv(0x03, Buffer.from([unused]), buf);
const utf8 = (s) => tlv(0x0c, Buffer.from(s, "utf8"));
const NULL = Buffer.from([0x05, 0x00]);
const explicit = (n, inner) => tlv(0xa0 + n, inner);

function oid(text) {
  const [a, b, ...rest] = text.split(".").map(Number);
  const out = [40 * a + b];
  for (const v of rest) {
    const chunk = [v & 0x7f];
    for (let x = v >> 7; x > 0; x >>= 7) chunk.unshift(0x80 | (x & 0x7f));
    out.push(...chunk);
  }
  return tlv(0x06, Buffer.from(out));
}

function time(d) {                                   // UTCTime until 2049, GeneralizedTime after
  const p = (n) => String(n).padStart(2, "0");
  const s = `${p(d.getUTCMonth() + 1)}${p(d.getUTCDate())}${p(d.getUTCHours())}${p(d.getUTCMinutes())}${p(d.getUTCSeconds())}Z`;
  return d.getUTCFullYear() < 2050
    ? tlv(0x17, Buffer.from(String(d.getUTCFullYear()).slice(2) + s))
    : tlv(0x18, Buffer.from(d.getUTCFullYear() + s));
}

const name = (cn) => seq(
  set(seq(oid("2.5.4.10"), utf8("cool-qul (local development)"))),
  set(seq(oid("2.5.4.3"), utf8(cn))),
);
const ext = (id, critical, value) => seq(oid(id), ...(critical ? [bool(true)] : []), octets(value));
const keyId = (spki) => crypto.createHash("sha1").update(spki).digest();

function certificate({ subject, issuer, publicKey, signingKey, issuerSpki, days, extensions }) {
  const spki = publicKey.export({ type: "spki", format: "der" });
  const serial = crypto.randomBytes(16);
  serial[0] &= 0x7f;
  const now = Date.now();
  const sha256rsa = seq(oid("1.2.840.113549.1.1.11"), NULL);
  const tbs = seq(
    explicit(0, int(Buffer.from([2]))),                               // version 3
    int(serial), sha256rsa, name(issuer),
    seq(time(new Date(now - DAY)), time(new Date(now + days * DAY))),
    name(subject), spki,
    explicit(3, seq(
      ...extensions,
      ext("2.5.29.14", false, octets(keyId(spki))),                     // subject key id
      ext("2.5.29.35", false, seq(tlv(0x80, keyId(issuerSpki ?? spki)))), // authority key id
    )),
  );
  const signature = crypto.sign("sha256", tbs, signingKey);
  const der = seq(tbs, sha256rsa, bits(signature));
  return `-----BEGIN CERTIFICATE-----\n${der.toString("base64").match(/.{1,64}/g).join("\n")}\n-----END CERTIFICATE-----\n`;
}

// ---- 1. the CA, made once --------------------------------------------------

fs.mkdirSync(DIR, { recursive: true });
let caMade = false;
if (!fs.existsSync(CA_CERT) || !fs.existsSync(CA_KEY)) {
  const { publicKey, privateKey } = crypto.generateKeyPairSync("rsa", { modulusLength: 2048 });
  const cn = `cool-qul dev CA (${os.hostname()})`;
  fs.writeFileSync(CA_CERT, certificate({
    subject: cn, issuer: cn, publicKey, signingKey: privateKey, days: 3650,
    extensions: [
      ext("2.5.29.19", true, seq(bool(true))),                              // CA: yes
      ext("2.5.29.15", true, bits(Buffer.from([0x06]), 1)),                // keyCertSign, cRLSign
    ],
  }));
  fs.writeFileSync(CA_KEY, privateKey.export({ type: "pkcs8", format: "pem" }), { mode: 0o600 });
  caMade = true;
}
const caCert = new crypto.X509Certificate(fs.readFileSync(CA_CERT));
const caKey = crypto.createPrivateKey(fs.readFileSync(CA_KEY));
fs.mkdirSync(path.dirname(PUBLIC_CA), { recursive: true });
fs.writeFileSync(PUBLIC_CA, caCert.raw);                                    // DER, for the phone

// ---- 2. the dev server certificate, for the current addresses -------------

const addresses = Object.values(os.networkInterfaces()).flat()
  .filter((a) => a && a.family === "IPv4" && !a.internal && !a.address.startsWith("169.254."))
  .map((a) => a.address);
const names = ["localhost", os.hostname().toLowerCase(), `${os.hostname().toLowerCase()}.local`];
const ips = ["127.0.0.1", ...addresses];
const wanted = JSON.stringify({ names, ips, ca: caCert.fingerprint256 });

let old = null;
try { old = JSON.parse(fs.readFileSync(INFO, "utf8")); } catch { /* none yet */ }
const valid = fs.existsSync(CERT) && fs.existsSync(KEY) && old?.wanted === wanted
  && new Date(new crypto.X509Certificate(fs.readFileSync(CERT)).validTo).getTime() - Date.now() > 30 * DAY;

if (!valid) {
  const { publicKey, privateKey } = crypto.generateKeyPairSync("rsa", { modulusLength: 2048 });
  const san = seq(
    ...names.map((n) => tlv(0x82, Buffer.from(n))),                                   // dNSName
    ...ips.map((ip) => tlv(0x87, Buffer.from(ip.split(".").map(Number)))),            // iPAddress
  );
  fs.writeFileSync(CERT, certificate({
    subject: `cool-qul dev server (${os.hostname()})`, issuer: caCert.subject.match(/CN=(.*)/)[1],
    publicKey, signingKey: caKey, issuerSpki: caCert.publicKey.export({ type: "spki", format: "der" }),
    days: 397,
    extensions: [
      ext("2.5.29.19", true, seq()),                                         // not a CA
      ext("2.5.29.15", true, bits(Buffer.from([0xa0]), 5)),                 // digitalSignature, keyEncipherment
      ext("2.5.29.37", false, seq(oid("1.3.6.1.5.5.7.3.1"))),                // TLS server
      ext("2.5.29.17", false, san),                                          // names and addresses
    ],
  }));
  fs.writeFileSync(KEY, privateKey.export({ type: "pkcs8", format: "pem" }), { mode: 0o600 });
  fs.writeFileSync(INFO, JSON.stringify({ wanted, made: new Date().toISOString() }, null, 1));
}

// ---- what to do ------------------------------------------------------------

const port = process.env.PORT || 3000;
console.log(`\nHTTPS for phones  (${valid ? "certificate up to date" : "new certificate made"})`);
console.log(`  works for: ${[...names, ...ips].join(", ")}`);
if (addresses.length === 0) console.log("  no Wi-Fi/LAN address found: is this PC connected?");
for (const a of addresses) console.log(`  open on the phone:  https://${a}:${port}`);
if (caMade) console.log("\n  NEW certificate authority made: install it on the phone (once):");
else console.log("\n  First time on a phone? Install the certificate authority once:");
console.log(`    1. On the phone open https://${addresses[0] ?? "<this PC>"}:${port}/cool-qul-ca.crt`);
console.log("       (tap Show Details > visit this website the first time), allow the download.");
console.log("    2. iPhone: Settings > Profile Downloaded > Install.");
console.log("       Then Settings > General > About > Certificate Trust Settings: turn on cool-qul dev CA.");
console.log("       Android: Settings > Security > Encryption & credentials > Install a certificate > CA certificate.");
console.log(`    (or send ${path.relative(WEB, CA_CERT)} to the phone yourself)\n`);
