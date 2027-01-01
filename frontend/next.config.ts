import type { NextConfig } from "next";

const backend = (process.env.BACKEND_URL ?? "http://127.0.0.1:8000").replace(/\/+$/, "");

const config: NextConfig = {
  devIndicators: false, // would show up on air
  turbopack: { root: import.meta.dirname },
  rewrites: async () => [
    { source: "/api/:path*", destination: `${backend}/api/:path*` },
    { source: "/media/:path*", destination: `${backend}/media/:path*` },
  ],
};

export default config;
