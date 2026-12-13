# Security policy

This project reads number plates, and its traffic desk stores plate readings, times, places and plate photos. These are personal data, so security problems matter even in a student project. Thank you for reporting them responsibly.

## Supported versions

Only the latest code on the `main` branch and the [online demo](https://krishnasidhvi.github.io/Capstone_DATA606/) built from it receive fixes. There are no release branches. If you run your own copy, update to the latest `main` to get fixes.

## Reporting a vulnerability

**Please do not report security problems in public issues, pull requests or discussions.**

Report them privately with GitHub's **[Report a vulnerability](https://github.com/krishnasidhvi/Capstone_DATA606/security/advisories/new)** form, on the repository's Security tab. Only the maintainers can see the report.

Please include:

- the part affected (public upload page, JSON API, traffic desk, `video.py`, online demo, Docker setup) and the commit you tested;
- steps to reproduce, or a proof of concept;
- what an attacker could do, for example read other people's readings, log in without a password, or run code on the server;
- any fix you suggest.

### What to expect

- We aim to acknowledge your report within 7 days and to keep you updated as we work on it.
- Once a fix is ready, we publish it on `main` and a GitHub security advisory describing the problem. We credit you in the advisory unless you ask us not to.
- Please give us reasonable time to fix the problem before you disclose it publicly. We will agree a date with you.

This is an academic project maintained by its authors in their own time, so there is no bug bounty.

## Scope

**In scope**, in this repository's code and default configuration:

- getting into the traffic desk without valid credentials, or doing more than a role allows (for example a viewer exporting data, or an officer managing users);
- reading, changing or deleting stored readings, plate photos, the watch-list or the audit log without permission;
- injection (SQL, template, command), cross-site scripting, cross-site request forgery that bypasses the app's protection, and unsafe handling of uploaded images or videos;
- API keys, passwords or session cookies leaking or being stored insecurely;
- the public page or the API without a key storing or logging plate data, which they are designed not to do;
- weaknesses in the `Dockerfile` or `deploy/` configuration as shipped;
- the online demo sending a visitor's photo anywhere, or running code it should not.

**Out of scope** (please use a [normal issue](https://github.com/krishnasidhvi/Capstone_DATA606/issues/new/choose) or report to the right party instead):

- wrong or missed plate readings, which are accuracy problems, not security problems;
- vulnerabilities in third-party packages (Flask, Ultralytics, ONNX Runtime and others) that do not depend on how this project uses them; report those upstream;
- problems in a deployment someone else runs, such as a weak `SECRET_KEY` or a missing HTTPS setup. Report those to its operator;
- denial of service by sending large volumes of requests, beyond what the built-in rate limit is meant to stop;
- attacks that need physical access to the server or an already compromised account or device.

## Testing safely

Test only against a copy you run yourself (see [Using the web app](README.md#using-the-web-app) and [Deploying](README.md#deploying)) or against the online demo, which runs entirely in your own browser. Do not test against deployments run by other people without their permission. Never access, keep or share real people's plate data. If you come across any, stop and tell us in your report.

We will not take action against anyone who reports a problem in good faith and follows this policy.

## How the app protects data

The [Privacy and lawful use](README.md#privacy-and-lawful-use) section of the README describes the safeguards:

- the public page stores nothing;
- the desk has log-in with three roles and an audit log;
- readings are deleted after a set number of days;
- forms are protected against cross-site request forgery;
- uploads are rate limited;
- session cookies are HTTP-only;
- API keys are stored only as hashes.

Reports that show one of these not working as described are especially welcome.
