// Cấu hình Vite cho ứng dụng React Frontend.
// Chức năng: Bật plugin React và cấu hình server dev chạy ở cổng 3000.

import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  server: {
    port: 3000,
  },
});
