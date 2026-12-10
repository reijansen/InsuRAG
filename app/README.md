# Demo application

The Streamlit interface belongs here. Keep interface code focused on the
question flow, evidence presentation, uncertainty, and the project's
informational scope.

## Run the app

From the repository root, install the project dependencies if needed, then run:

```powershell
streamlit run app/streamlit_app.py
```

Or, from this directory, run:

```powershell
streamlit run streamlit_app.py
```

The app supports a temporary, multi-turn question flow, but does not yet connect
retrieval, context screening, answer generation, or citations. Each submitted
question receives a clearly labeled placeholder; the app does not present
insurance facts as generated answers.

The app uses Streamlit's native controls and configurable light and dark themes
in `.streamlit/config.toml`. Light mode uses Streamlit's Anthropic-inspired
palette; dark mode uses Spotify-inspired charcoal surfaces with blue accents.
Poppins loads from Google Fonts and is also bundled locally in `app/static/`
under its SIL Open Font License for self-hosted serving. Conversation messages
and optional context stay in the active Streamlit session. **New chat** clears
both. The app does not save chat history or create persistent user profiles.

The sidebar logo and browser-tab favicon are stored at
`app/assets/insurag_logo.png` and `app/assets/insurag_favicon.png`. Both use
transparent backgrounds.
