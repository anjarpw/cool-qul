/** @type {import('next').NextConfig} */
const nextConfig = {
  reactStrictMode: true,

  // Open the dev server from a phone on the same Wi-Fi (npx next dev -H 0.0.0.0, then
  // http://<this PC's IPv4>:3000). Next.js blocks dev requests from any other address unless
  // listed here. These are the private home/office network ranges; a * is one part of the address.
  // Dev only: `next start` does not use it.
  allowedDevOrigins: ["192.168.*.*", "10.*.*.*", "172.*.*.*"],
};

export default nextConfig;
