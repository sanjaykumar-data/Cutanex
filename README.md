# CutaneX — Research workspace

CutaneX is an educational research prototype. **It is not a diagnostic service.**
The existing monochrome visual identity is retained. The web demo accepts no patient
photos, clinical symptoms, or medical records; it runs a fixed synthetic-example
classifier with anonymized class labels.

## Development

Install runtime requirements (`pip install -r requirements.txt`), start
`python api.py`, and run `npm ci && npm run dev` in `frontend/`.
The local Vite proxy forwards `/api` calls. SQLite is used only outside Vercel.
Vercel deployments must use hosted PostgreSQL; apply
`migrations/001_auth.sql` against the database before deploying.
Use separate preview and production databases. Set env keys from `.env.example`
in your secret manager, never in Git. Production Google callback:
`https://cutanex.vercel.app/api/auth/google/callback`.
It must exactly match a redirect URI registered for your Google OAuth client.

Sign-in uses server-side revocable sessions and HttpOnly cookies, OAuth state and
PKCE, verified Google email, and rate-limited password operations. The former fake
GitHub identity is disabled. Password reset emails require an SMTP configuration.
Existing email sign-up is not clinically identity-verified; do not use it for
collecting health records. Do not connect live data to the preview environment.

## Research model

`python train_research_demo.py` trains and tunes logistic regression on the
repository's original synthetic-data generator. Identical feature patterns are
grouped across the split and cross-validation. It exports a tiny JSON model;
runtime inference does not need pandas, NumPy, scikit-learn, or joblib.

The report in `models/research_demo.json` is an internal synthetic test, not
evidence of medical accuracy. No clinical model is enabled.

To research image fine-tuning, install `requirements-training.txt` and run
`python train_validated_images.py path/to/manifest.csv --pretrained` with a
lawfully obtained, deidentified and permission-cleared dataset. The manifest
requires relative image paths, reference labels, and pseudonymous patient IDs.
Do not include the dataset or real patient identifiers in this public repo.
The script separates patients, rejects exact duplicate images, and reports
held-out class-level performance. It does not prove clinical safety: external
validation, representative populations, clinical oversight, calibration, uncertainty
testing, privacy review, and applicable regulatory assessment remain necessary.
The earlier image code lacked its required weights; those artifacts are not
silently substituted with placeholder predictions.

## Tests

`python -m unittest discover -s tests`; `npm run build` from frontend.
Deploy to a preview branch, check `/api/health` and
`/api/health/database`, verify cookie authentication with fictional credentials
and run fixed examples. Verify production OAuth redirect and callback separately.
