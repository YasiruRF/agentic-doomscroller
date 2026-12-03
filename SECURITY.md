# Security Policy

Please **do not** open public issues for security problems.

Report vulnerabilities privately through
[GitHub private vulnerability reporting](https://github.com/YasiruRF/agentic-doomscroller/security/advisories/new).
You'll get a response as soon as possible.

Notes for users:
- The dashboard has no authentication and controls a logged-in browser. Run it on `localhost` only,
  never expose port 8000 to the internet.
- Your Instagram session lives in `data/ig_profile`; API keys live in `.env`. Keep both private.
