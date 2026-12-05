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

The current app is a Phase 1 shell. It does not yet connect retrieval, context
screening, answer generation, or citations. Its placeholder response is
explicitly labeled and does not present insurance facts as generated answers.

The app uses Streamlit's native controls and the light teal theme configured in
`.streamlit/config.toml`. Conversation messages and optional context stay in
the active Streamlit session. **New chat** clears both. The app does not save
chat history or create persistent user profiles.

The sidebar logo and browser-tab favicon are stored at
`app/assets/insurag_logo.png` and `app/assets/insurag_favicon.png`. Both use
transparent backgrounds.
