import { createApp } from "./app.js";

createApp({
  document,
  fetch: window.fetch.bind(window),
  copy: (text) => navigator.clipboard.writeText(text),
});