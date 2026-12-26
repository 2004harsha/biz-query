# Deploy BizQuery for free

**Streamlit Community Cloud** hosts the app. **Groq** writes the answers, because the free server is too small for the chat model. Both have free plans.

## 1. Get a Groq key

1. Sign in at https://console.groq.com and open **API Keys**.
2. Create a key and copy it. Treat it like a password: never put it in the code or on GitHub.

## 2. Put the project on GitHub

First check which email Git will put on your commits, because it is public:

```bash
git config user.email
```

If it isn't your personal one, set it for this project only:

```bash
git config user.email "your-personal-email"
```

Then, from the project folder:

```bash
git add -A
```

```bash
git commit -m "Rebuild BizQuery with hybrid search, cited answers and a benchmark"
```

```bash
git push
```

If `git push` says **Permission denied (publickey)**, this computer has no GitHub SSH key. Switch to HTTPS and push again. It will ask you to sign in:

```bash
git remote set-url origin https://github.com/2004harsha/ai-powered-semantic-search-.git
```

`.gitignore` already keeps out `.venv`, your keys, `RESUME.md` and `INTERVIEW.md`.

## 3. Deploy

1. Go to https://share.streamlit.io and sign in with GitHub.
2. Click **Create app** and choose the option that says you already have an app.
3. Pick your repository and branch `main`, and set the file path to `app.py`.
4. Open **Advanced settings** and choose Python **3.11**.
5. In **Secrets**, paste this line with your own key:

   ```toml
   GROQ_API_KEY = "your-key-here"
   ```

6. Save and deploy. The first start takes several minutes while it installs everything and downloads the search models.

## 4. Check it

1. The first page shows the upload box and 0 documents.
2. Upload a PDF and ask "summarise this document". A paragraph should appear.
3. Refresh the page. The document should be gone.

## If something goes wrong

| What you see | What to do |
|---|---|
| Answers are single quoted sentences, or it keeps saying "I couldn't find this" | The key is missing. Add it under the app's **Settings > Secrets**, then reboot the app |
| "The answer service rejected the API key" | Create a new key and replace the old one in Secrets |
| "The free answer limit has been reached" | Wait a while. Groq's free plan limits requests per minute and per day |
| "The answer service returned an error (404)" | Groq retired the model. Add `LLM_MODEL = "model-name"` in Secrets, using a name from https://console.groq.com/docs/models |
| The app is asleep | Normal after about 12 hours without visitors. Open the link and wake it |

## Run it on your own computer

Copy everything except `.venv`, which only works on the computer it was made on. Then, with Python 3.11:

```bash
python3.11 -m venv .venv
```

```bash
.venv/bin/pip install -r requirements.txt
```

```bash
.venv/bin/streamlit run app.py
```

On Windows, use `.venv\Scripts\` instead of `.venv/bin/`. Without a Groq key, a Mac or Windows computer uses the built-in chat model: a 3 GB download that needs about 5 GB of free memory. To use Groq instead, create `.streamlit/secrets.toml` containing the line from step 3.
