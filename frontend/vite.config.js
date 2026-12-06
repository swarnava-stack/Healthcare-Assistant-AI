import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// The proxy lets the frontend call "/api/..." during development, so no CORS
// configuration and no hardcoded port in the React code.
export default defineConfig({
  plugins: [react()],
  server: {
    host: "127.0.0.1",
    port: 5173,
    strictPort: true,
    proxy: {
      "/api": {
        target: "http://127.0.0.1:5000",
        changeOrigin: true,
      },
    },
  },
});
