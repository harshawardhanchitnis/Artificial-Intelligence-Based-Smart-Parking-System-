import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  agentRules: false,
  experimental: { agentUpgrade: false },
  output: "standalone",
  reactStrictMode: true,
};

export default nextConfig;
