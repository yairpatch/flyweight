// The desktop app opens light, like its design; the theme picked in Settings
// wins from then on. Imported before the chat's store, which reads the key.
const KEY = "flyweight.theme";
try {
  if (localStorage.getItem(KEY) === null) localStorage.setItem(KEY, "light");
  const theme = localStorage.getItem(KEY);
  if (theme === "light" || theme === "dark") document.documentElement.setAttribute("data-theme", theme);
} catch {
  /* storage is off: follow the system */
}
export {};
