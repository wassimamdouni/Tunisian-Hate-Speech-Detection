"""Light/dark switch.

Streamlit has no Python command to change the theme, so the switch uses the theme
buttons of Streamlit's own menu (hidden by the CSS in webcode.py). If a new Streamlit
version changes that menu, it saves the choice and reloads the page instead.
"""
import streamlit as st

HTML = """
<button type="button" role="switch">
  <svg viewBox="0 0 24 24" aria-hidden="true"><path/></svg><span class="track"><span class="thumb"></span></span>
</button>
"""

CSS = """
button { display: flex; align-items: center; gap: .5rem; height: 2.5rem; padding: 0 .25rem; border: 0;
  background: none; color: var(--st-text-color); cursor: pointer; border-radius: var(--st-base-radius); }
button:focus-visible { outline: 2px solid var(--st-primary-color); outline-offset: 2px; }
svg { width: 1.375rem; height: 1.375rem; fill: currentColor; }
.track { width: 2.5rem; height: 1.375rem; padding: .1875rem; box-sizing: border-box; border-radius: 1rem;
  background: #708499; direction: ltr; }
.thumb { display: block; width: 1rem; height: 1rem; border-radius: 50%; background: #fff; }
[aria-checked="true"] .track { background: var(--st-primary-color); }
[aria-checked="true"] .thumb { transform: translateX(1.125rem); }
@media (prefers-reduced-motion: no-preference) { .thumb { transition: transform .15s; } }
"""

JS = """
const SUN = "M12 7a5 5 0 1 0 0 10 5 5 0 0 0 0-10zM11 1h2v4h-2zM11 19h2v4h-2zM1 11h4v2H1zM19 11h4v2h-4z" +
  "M3.5 4.9l1.4-1.4 2.9 2.8-1.5 1.5zM16.2 17.7l1.5-1.5 2.8 2.9-1.4 1.4zM19.1 3.5l1.4 1.4-2.8 2.9-1.5-1.5z" +
  "M6.3 16.2l1.5 1.5-2.9 2.8-1.4-1.4z"
const MOON = "M12 3a9 9 0 1 0 9 9c0-.5 0-.9-.1-1.4A5.4 5.4 0 0 1 13.400 3.100 9 9 0 0 0 12 3z"

function isDark(element) {
  const probe = document.createElement("span")
  probe.style.color = "var(--st-background-color)"
  element.append(probe)
  const [r, g, b] = getComputedStyle(probe).color.match(/[\\d.]+/g).map(Number)
  probe.remove()
  return r + g + b < 384
}

async function setTheme(name) {
  const item = () => document.querySelector(`[data-testid="stMainMenuItem-theme-${name}"]`)
  document.querySelector('[data-testid="stMainMenuButton"]')?.click()
  for (let i = 0; i < 20 && !item(); i++) await new Promise(done => setTimeout(done, 25))
  if (item()) {
    item().click()
    // Close the hidden menu if choosing a theme left it open.
    await new Promise(done => setTimeout(done, 50))
    if (item()) document.querySelector('[data-testid="stMainMenuButton"]').click()
  } else {
    localStorage.setItem(`stActiveTheme-${location.pathname}-v2`, JSON.stringify(name))
    location.reload()
  }
}

export default function ({ data, parentElement }) {
  const button = parentElement.querySelector("button")
  const dark = isDark(button)
  button.setAttribute("aria-checked", dark)
  button.setAttribute("aria-label", data.label)
  button.title = data.label
  button.querySelector("path").setAttribute("d", dark ? MOON : SUN)
  button.onclick = async () => {
    await setTheme(dark ? "Light" : "Dark")
    button.focus()
  }
}
"""

_component = st.components.v2.component("theme_switch", html=HTML, css=CSS, js=JS)


def theme_switch(label):
    _component(data={"label": label}, key="theme_switch", width="content", height="content")
