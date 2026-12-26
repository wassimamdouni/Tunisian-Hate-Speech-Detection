from pathlib import Path

import pandas as pd
import streamlit as st

from model_store import LIGHT, find_models, is_latin, load_model, part_names, version_of
from text_cleaning import clean_text, has_content
from theme_switch import theme_switch
from translations import LANGUAGES, TEXTS

# The best model (see models/combined), selected when the page opens.
DEFAULT_MODEL = "combined"
# Write FINAL_MODEL = "combined" to hide the model list and run only that model.
FINAL_MODEL = None

MAX_COMMENTS = 200

# To use your own photo, add it as banner.jpg or banner.png in the assets folder.
BANNERS = [Path(__file__).parent / "assets" / name for name in ("banner.jpg", "banner.png", "banner.svg")]


@st.cache_resource(max_entries=4, show_spinner=False)
def get_model(path, version):
    return load_model(path)


def style_of(label):
    """Return the (colour, icon) of an answer."""
    if label.lower() in ("normal", "not hate"):
        return "green", ":material/check_circle:"
    if label.lower() in ("abusive", "offensive"):
        return "orange", ":material/warning:"
    return "red", ":material/block:"


def t(key, **values):
    """Text of the app in the current language."""
    return TEXTS[language][key].format(**values)


def answer_name(label):
    return TEXTS[language]["answers"].get(label.lower(), label)


def model_name(name):
    return TEXTS[language]["model_names"].get(name, name)


def wrong_alphabet(model, texts):
    """True if a model alone gets a comment in an alphabet it never learned."""
    return hasattr(model, "trained_on") and not all(map(model.trained_on, texts))


def show_result(name, model, text, label, confidence):
    colour, icon = style_of(label)
    with st.container(border=True, height="stretch"):
        st.markdown(f"**{name}**")
        st.subheader(f":{colour}[{icon} {answer_name(label)}]", anchor=False)
        if confidence is not None:
            st.progress(confidence, text=t("confidence", value=f"{confidence:.0%}"))
        st.caption(t("latin") if uses_latin_model(model, [text]) else describe(model))
        if wrong_alphabet(model, [text]):
            st.caption(f":orange[{t('alphabet')}]")


def uses_latin_model(model, texts):
    return getattr(model, "latin_model", None) is not None and any(map(is_latin, texts))


def cell_style(label):
    tints = {"green": "rgba(40, 160, 90, .18)", "orange": "rgba(230, 140, 30, .22)", "red": "rgba(220, 50, 60, .18)"}
    return f"background-color: {tints[style_of(label)[0]]}"


def describe(model):
    parts = [model.description, t("labels", labels=", ".join(map(answer_name, model.labels)))]
    if "Macro F1" in model.test_scores:
        parts.append(t("score", value=f"{model.test_scores['Macro F1']:.3f}"))
    return " · ".join(parts)


# First visit: the language of the browser if available. The choice is kept in the page address.
browser_language = (st.context.locale or "")[:2]
default_language = browser_language if browser_language in LANGUAGES else "en"
language = st.session_state.get("lang") or default_language

with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
    language = st.segmented_control(t("language"), list(LANGUAGES), format_func=LANGUAGES.get, key="lang",
                                    default=default_language, required=True, bind="query-params",
                                    label_visibility="collapsed")
    theme_switch(t("theme"))

st.set_page_config(page_title=t("title"), page_icon=":material/forum:")
# In the text boxes, each line follows its own direction: Arabic from the right, Latin from the left.
st.html("<style>.st-key-one textarea, .st-key-many textarea "
        "{unicode-bidi: plaintext; text-align: start; font-size: 1.125rem; line-height: 1.7}"
        ".st-key-one textarea::placeholder, .st-key-many textarea::placeholder {text-align: right}"
        # Replaced by the theme switch, which still uses it.
        "[data-testid=stMainMenu], [data-testid=stMainMenuPopover] {visibility: hidden}</style>")
if language != "en":  # Streamlit shows this hint in English only
    st.html("<style>[data-testid=InputInstructions] {display: none}</style>")
if language == "ar":
    st.html("<style>[data-testid=stMainBlockContainer] {direction: rtl}"
            "[data-testid=stDataFrame] {direction: ltr}"
            ":is([data-testid=stMarkdown], [data-testid=stHeading], [data-testid=stCaptionContainer]),"
            ":is([data-testid=stMarkdown], [data-testid=stHeading], [data-testid=stCaptionContainer]) *"
            "{text-align: right}"
            # Mirror the joined buttons, so that their rounded corners are on the outside.
            "[role=radiogroup] {direction: ltr; transform: scaleX(-1)}"
            "[role=radiogroup] button > * {transform: scaleX(-1)}"
            "[data-testid=stTooltipIcon] {margin-inline-start: .375rem}</style>")

banner = next((path for path in BANNERS if path.exists()), None)
if banner:
    st.image(str(banner), width="stretch", alt="")  # decorative
st.title(t("title"), anchor=False)
st.markdown(t("intro"))

available = find_models()
parts = {part: name for name, path in available.items() for part in part_names(path)}
# Best model first, then the models it contains, then the others.
choices = sorted([*available, *parts], key=lambda name: (name not in (DEFAULT_MODEL, LIGHT), name not in parts))
if LIGHT in available:
    st.caption(t("light"))
if FINAL_MODEL is not None and FINAL_MODEL not in available:
    st.error(t("no_final", name=FINAL_MODEL))
    st.stop()
if not available:
    st.error(t("no_model"))
    st.stop()

with st.container(border=True):
    mode = st.segmented_control(t("input"), ["one", "many"], format_func=t, key="mode", default="one",
                                required=True, label_visibility="collapsed")
    several = mode == "many"
    if FINAL_MODEL is not None:
        chosen = [FINAL_MODEL]
    else:
        chosen = st.pills(t("models"), choices, selection_mode="multi", key="models", format_func=model_name,
                          default=choices[:1], help=None if LIGHT in available else t("models_help"))
    with st.form("comments", border=False):
        text = st.text_area(
            t("comments") if several else t("comment"),
            key=mode,
            placeholder="اكتب تعليق هنا",
            height=220 if several else 120,
        )
        if st.form_submit_button(t("analyze"), key="analyze", type="primary", icon=":material/search:", width="stretch"):
            # Kept, so that selecting another model updates the answers at once.
            st.session_state.analyzed = (mode, text)

analyzed_mode, text = st.session_state.get("analyzed", (None, ""))
if analyzed_mode != mode:
    st.stop()
if not chosen:
    st.warning(t("select_model"))
    st.stop()

comments = [c.strip() for c in (text.splitlines() if several else [text]) if c.strip()]
usable = [c for c in comments if has_content(clean_text(c))]
if not usable:
    st.warning(t("no_word"))
    st.stop()
if len(usable) < len(comments):
    st.info(t("skipped", count=len(comments) - len(usable)))
if len(usable) > MAX_COMMENTS:
    st.warning(t("too_many", count=MAX_COMMENTS))
    usable = usable[:MAX_COMMENTS]

answers = {}
for name in chosen:
    # One broken model must not hide the answers of the others.
    try:
        with st.spinner(t("loading")):
            path = available[parts.get(name, name)]
            model = get_model(path, version_of(path))
            if name in parts:
                model = model.part(name)
        answers[name] = model, model.predict(usable)
    except Exception as error:
        st.error(t("failed", name=model_name(name), error=f"{type(error).__name__}: {error}"))

if several and answers:
    table = pd.DataFrame({t("comment"): usable})
    styles = pd.DataFrame("", index=table.index, columns=[t("comment"), *map(model_name, answers)])
    for name, (model, results) in answers.items():
        name = model_name(name)
        table[name] = [answer_name(x) if conf is None else f"{answer_name(x)} ({conf:.0%})" for x, conf in results]
        styles[name] = [cell_style(x) for x, _ in results]
        given = [x for x, _ in results]
        badges = " ".join(f":{style_of(x)[0]}-badge[{answer_name(x)}: {given.count(x)}]"
                          for x in dict.fromkeys([*model.labels, *given]))
        st.markdown(f"**{name}** {badges}")
        st.caption(describe(model))
        if uses_latin_model(model, usable):
            st.caption(t("latin"))
        if wrong_alphabet(model, usable):
            st.caption(f":orange[{t('alphabet')}]")
    st.dataframe(table.style.apply(lambda _: styles, axis=None), hide_index=True, alt=t("table"))
elif answers:
    with st.grid(min(len(answers), 2)):
        for name, (model, results) in answers.items():
            show_result(model_name(name), model, usable[0], *results[0])

st.caption(t("note"))
