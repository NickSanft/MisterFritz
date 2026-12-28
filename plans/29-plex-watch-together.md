# 29. Plex, and watching together

[← back to index](README.md) · [plan 19: one installer](19-one-installer.md) · [plan 25: Google in the installer](25-google-in-the-installer.md) · [plan 28: look and flair](28-look-and-flair.md) (F40, `/watch`) · [decisions](DECISIONS.md)

_Written 27 December 2026, from the tree at `e53cfe2`. The owner asked for research into something that installs a Plex server and Plex's Watch Together and ties both to Fritz, so that he can look for a video on the server and share a link that everyone can watch together. Two readers went through Plex's and Discord's documentation, forums and source: one for the server's install, sign-in and API, one for Watch Together and every other way to watch in step. I read the findings that decide the design again on Plex's and Discord's own pages. The owner answered seven questions that day, and added a point of their own ([Your answers](#your-answers)). Nothing here is built, and nothing was installed or downloaded to write it. The slices are C0 to C10 (C for cinema). Plan 14's build conventions hold: tests in scratch, one commit at a time, the owner's review before each push._

---

## The short version

- **What was asked for, as worded, doesn't exist.** Plex's Watch Together has no link. A session is started by hand inside a Plex app, with friends picked from a list. Every viewer needs a Plex account, has to be the host's Plex friend, and needs a share of the library. Plex offers no public link to a film either, and never has.
- **Your friends use only Discord,** so Plex's own Watch Together can serve the people in your home and nobody else you named.
- **So the plan has two stages.**
  - **Stage 1 (C0 to C5): Plex, with Fritz as the finder.** His setup installs Plex Media Server on this PC, signs it in and makes its library. Asked for a film in a server, he posts a card with a button that opens it in Plex. At home, one of you plays it, or starts Watch Together there. All of it uses Plex's documented API. Size: about a plan 25.
  - **Stage 2 (C6 to C10): a screening room inside Discord.** A button under his card opens a room of our own in the voice channel, and everybody in it watches in step with nothing but Discord. This is the one that gives your friends what you asked for. It is much bigger, it opens a door from the internet to this PC, and it shows films outside Plex's own sharing. It starts with a small trial (C6) that decides whether it is built at all.
- **Access is by name, in each server.** You switch Plex on for a server and name who may ask there, about ten people in the larger one. The same list is who may enter the room later.
- **Money.** Stage 1 at home costs nothing. A Plex Pass ($6.99 a month, $69.99 a year) buys watching from outside the home in Plex's apps for everybody you share with, and the graphics card's help in converting video. A lifetime pass has cost $749.99 since July 2026.
- **One correction to what I told you while asking:** Plex's Remote Watch Pass is $2.99 a month, not $1.99. That was its launch price.

## Your answers

Asked and answered on 27 December 2026.

| Question | Your answer | What it does to the plan |
|---|---|---|
| Do you already run a Plex server? | No, new to Plex | Setup installs the server here and makes the library (C3). |
| Do you have a Plex Pass? | No, but I'd get one | Nothing in stage 1 needs it at home. C3 shows whether the account has one, and what it would add. |
| Who would watch with you? | People in my home, and friends with Discord only | Stage 1 serves the home. Only stage 2 reaches the friends. |
| Which way should the plan go? | Plex first, Discord room later | Two stages, the second built only if you still want it then. |
| Who may ask him what is in the library? | People in my servers | Asked in a server, not in private messages with others. Narrowed by the last row. |
| How big are the servers? | One has 25 or more | Discord's limit on unverified Activities bites there (see [Discord's side](#discords-side)). |
| Should he help invite people to your Plex library? | No, leave it out | No invitations, and no undocumented call to plex.tv. |
| *(yours, unasked)* | Allow individuals per server: the large one has over 25, about 10 would be allowed | Access is a list of named people for each server (C2), and the room's list too (C9). |

## What there is now (read from `e53cfe2`)

- **Nothing for Plex.** No setting, module or page names it.
- **`/watch` is an idea, not a command.** Plan 28's F40 is a YouTube link with a button that opens Discord's own Watch Together (a plain link to that Activity, tried by the owner on 26 December). It isn't built. Discord's Watch Together plays YouTube only.
- **How his setup gets other programs today.** Ollama: Settings opens Ollama's download page and waits until it answers (`setup.rs`). Google's parts, his voice and his hearing: fetched on a click, each file checked by its hash, into a folder of their own (plans 19 and 25, `voice_fetch.rs`). Steps that the brain's Python runs for the desk keep one contract: JSON in, JSON lines out, `done` or `failed` (`setup_steps.py`).
- **Optional parts are switches.** `GW2_ENABLED`, `GOOGLE_MCP_ENABLED`, `RELAY_AGENT_TOOL_ENABLED`. Every setting needs a line in `.env.example`, a row in the README and a place in `bring_over.py`'s lists; tests hold all three.
- **Secrets are sealed, not written as text.** `secret_box.py` seals the Guild Wars 2 keys with Windows' own protection.
- **Tools go by place.** Polls and events are offered to the model only in a server channel (`discord_polls.Here`). His cards on Discord come from one kit, each with a plain twin for phones (`discord_cards.py`). He already makes server events (`discord_events.py`).
- **He has small clients of his own** for outside services (`gw2_client.py`), tried against stand-ins, with no network in the tests.
- **discord.py is 2.7.1,** which can answer a button by opening an Activity (`launch_activity`, new in 2.6).
- **ffmpeg isn't on this PC.** His log says so at every start. Stage 2 may need it.
- **The brain already serves pages** (the admin panel and the web chat, on uvicorn and starlette) and a WebSocket for the desk.

## What the research found

Each line says how sure it is: **(Plex)** or **(Discord)** means their own page, read on 27 December 2026; **(reported)** means users or other projects say so and nobody official does; **(untried)** means it has to be seen on a real install.

### Watch Together today

- It is back. Plex took it out of its new apps in 2025 and returned it on 15 December 2026: phones, Android TV, Apple TV and Fire TV from version 2026.24.0, Roku "coming soon", beside Plex Web, Plex Desktop and Plex HTPC, which never lost it. **(Plex)**
- The feature itself is free. **(Plex**, a page last changed in February 2025**)**
- It plays your own films and episodes, and Plex's free catalogue. Pausing or seeking moves everybody. Subtitles and audio are each viewer's own. A session's row goes after three hours. **(Plex)**
- Nobody can be invited once a session has started, by Plex's page. Two third-party clients say otherwise. **(sources disagree)**
- Every viewer is a Plex friend of the host and has the library shared. Friendship alone isn't enough. **(Plex)**
- There is no number for how many can join: it is what the PC and the line can serve at once. **(Plex)**

### No link, and no documented way to start one

- No link, deep link, code or address joins a session. An invitation appears as a row inside the invited person's Plex app. **(not found anywhere)**
- Plex's published API (developer.plex.tv, 218 paths, since September 2025) has nothing for Watch Together, friends, invitations or sharing. **(Plex)**
- Plex has no public or guest link to a film in a personal library. People have asked since 2018. **(reported)**
- An undocumented service does exist (`together.plex.tv`), and three hobby clients drove it in late 2026. See [not taken](#considered-and-not-taken), 1.

### A link to one title

- `https://app.plex.tv/desktop/#!/server/<the server's id>/details?key=%2Flibrary%2Fmetadata%2F<the title's key>` opens that title's page in Plex's web app, for a signed-in account that has the library. It is the form python-plexapi builds, not one Plex documents. **(reported)**
- What somebody without access sees there: not written anywhere. Expect Plex's sign-in. **(untried)**
- The Share button in Plex's apps gives a link to Plex's own catalogue page for the film, not to your copy. **(reported)**

### Money

- Since 29 April 2025, watching your own video from outside the home network needs a pass: the server's owner has a Plex Pass (then everybody they share with watches free), or the viewer has a Plex Pass or a Remote Watch Pass. **(Plex)**
- That holds in the web app too, both app.plex.tv and the one the server carries. **(Plex)** So a link handed to a friend elsewhere plays only if somebody pays.
- Inside the home network it is free. "Home" means the app reaches the server on the same subnet. A VPN counts as outside. **(Plex)**
- Plex Pass: $6.99 a month, $69.99 a year, a five-year one, and $749.99 for life since 1 July 2026. Remote Watch Pass: $2.99 a month. **(Plex)**
- Plex Pass only: the graphics card converting video, downloads, skipping intros, limits on what a share may see. **(Plex)**
- Relay, Plex's fallback when the server can't be reached directly, is capped at 2 Mbps and still needs a pass. **(Plex)**

### Installing it, and signing it in

- The current installer is named by `https://plex.tv/api/downloads/5.json`, with no sign-in: today 1.43.6.11212 of 23 November 2026, 64-bit, 96 MB. winget knows it as `Plex.PlexMediaServer`. **(Plex)**
- The hash Plex publishes for it is SHA-1. **(Plex)** That is weak, so C3 also checks who signed the file.
- It is an Inno Setup installer for the whole machine, and it raises itself: Windows asks its question (UAC) once, whatever switch is given. **(Plex's packaging; reported)**
- Plex documents no quiet install. `/VERYSILENT /SUPPRESSMSGBOXES /NORESTART` is reported to work, and the server to start by itself afterwards. **(reported, untried on this version)**
- Once installed it is a tray program of the signed-in Windows user, not a service: it runs only while you are signed in. Its data is in `%LOCALAPPDATA%\Plex Media Server`, its settings in the registry under `HKCU\Software\Plex, Inc.\Plex Media Server`, its port is 32400. **(Plex)**
- `GET http://127.0.0.1:32400/identity` needs no token and says which server it is, its version and whether it is claimed. While starting, the server answers everything with 503. **(Plex)**
- **A fresh Windows server must be claimed for a Plex account before it is of any use,** even at home (since 1.32.2). Plex's way: its tray's *Open Plex…*, then signing in at plex.tv in a browser. **(Plex)** One sign-in by you, in your browser, can't be avoided.
- Whether a program can make that claim for you, with a four-minute claim token, is **not confirmed**: Windows users reported it working in September 2025, a Mac user got refused in March 2026. C0 tries it.
- A program gets your account's token the documented way: it asks plex.tv for a PIN, opens `app.plex.tv/auth` in your browser, and waits until you approve. Plex recommends a newer form with a key of the program's own and seven-day tokens. The older one still works, with no end announced. **(Plex)**
- After the claim, everything has a documented call: making a library for a folder, scanning it, searching, reading settings, checking for and applying updates. Plex's own setup wizard isn't needed. **(Plex's API; the whole run untried on Windows)**
- Plex said in December 2026 that anybody on 1.43.5 or older should update, for security fixes. So setup always takes the version the listing names, never one of ours. **(Plex)**

### Searching

- `GET /hubs/search?query=…` searches every library, forgives spelling, matches parts of words and is built to be called as somebody types. A result has its key, title, year, kind, summary, length and the path of its poster. **(Plex)**
- A poster is a path on your server that needs your token, so it can't be linked in a message. It has to be fetched and sent as a file.
- python-plexapi (4.18.3, September 2026, BSD-3-Clause, alive) wraps all of this, and the undocumented plex.tv calls as well. It is unofficial and blocking.
- Plex matches films by how the files are named: `Movies\Alien (1979)\Alien (1979).mkv`, `TV Shows\Show (2001)\Season 01\Show (2001) - s01e01.mkv`. Films and shows want a library each. **(Plex)**

### Reaching the server from outside

- Remote Access needs the server signed in, and a way in: the router opens a port by itself (UPnP), or you forward one to 32400. **(Plex)**
- Behind a provider's shared address (carrier-grade NAT) no forwarded port works. Only Relay does, at 2 Mbps. **(Plex)**
- The server says which of these is the case (`GET /myplex/account`), in words a program can read. **(Plex)**
- Stage 1 at home needs none of it.

### Discord's side

- Discord's own Watch Together is YouTube only. Nobody offers a ready-made Plex Activity. **(Discord; not found)**
- A bot can't send video into a voice channel. The programs that do it run on a user's account, which Discord's guidelines forbid (rule 14, in force since 29 September 2025). **(Discord)**
- An Activity is a web page of ours in a frame inside Discord, on desktop, phone and web. A button under a bot's message can open it. **(Discord)**
- All of an Activity's traffic goes through Discord's proxy, to hosts named in the Developer Portal. Ordinary web requests and WebSockets work. WebRTC doesn't. So video has to be plain HTTPS from a host the internet can reach. What Discord's proxy allows in size and speed for video isn't written. **(Discord; the limits not found)**
- **An unverified Activity "can only be launched in servers with fewer than 25 members".** The same page gives two ways to let people in before that: members of the developer team, and **up to 50 App Testers**. A tester has to be your Discord friend, accepts an invitation by e-mail, and may have to switch on *Application Test Mode* with the app's ID. **(Discord)**
- Whether a tester can open it in a server of 25 or more isn't said in so many words. **(untried: C6 sees it first)**
- Verifying the app would lift the limit. It needs your identity, and **a verified app can't switch Public Bot off (Discord)**, which Fritz warns about at every start. So verifying is out.
- The owner sharing their screen works today with no building: up to 50 viewers, about 720p on a free account, one choice of sound and subtitles for all. **(Discord, from excerpts)**

### What others have built

- **SyncLounge** (MIT) gave Plex rooms with a short link. Its last release is from December 2024, its hosted site is gone, and every viewer signs in with Plex anyway.
- **Rooms in front of Plex, in a browser or as a Discord Activity:** Playdarr, uburoom, Plex Discord Theater, drocsid, movie-night. All are months old with next to no users, most say of themselves that they were written by a model and never audited, and each wants a door from the internet to the PC. They show the shape works: the room asks the media server for a stream with one credential and hands it to people who never sign in to Plex.
- **Jellyfin's SyncPlay** has no paywall, but needs an account on the server for each viewer and has no link either.

### The rules

- **Plex's terms** (revised 30 October 2025, read in full where quoted):
  - Nobody may distribute "all or part of the Plex Solution". So Fritz never carries Plex's installer: setup fetches it from Plex.
  - Software that calls the server is expected ("Interfacing Software"). Its maker answers for it.
  - No taking apart or reverse-engineering.
  - No "replicating any exclusive Plex Pass functionality", and none without a valid pass. No service that "performs substantially the same functionality".
  - Others may use your Plex as "Authorized Users", which the terms define as immediate family. Plex's help pages say family and close personal friends.
- **Discord:** nothing forbids an Activity that shows video. Its copyright page forbids giving "unauthorized access to copyrighted material, including through live-streams".
- **My reading, not a lawyer's.** Stage 1 is what Plex built its API for. Stage 2 hands your stream to people outside Plex's sharing, which Plex documents nowhere and which its terms can be read against, pass or no pass. Whether showing a given film to friends is allowed is a matter of that film's licence, whatever the tool. That call is yours, and C6 is where it is made.

## What is hard, and what isn't

- **Not hard:** finding a title and posting a card. A dozen documented calls.
- **Fiddly, and seen only on a real install:** the quiet install, the claim, and which of two forms the server takes for a new library. C0 is a morning that settles all three.
- **Not ours to fix:** Plex's model is accounts and shares. No amount of building gives Plex a link.
- **Hard:** stage 2. A page that plays in step for ten people, a server that hands each of them a stream, a door to the internet that lets in nobody else, and Discord's gate for testers.
- **This PC is a laptop.** Films play only while it is on, awake and you are signed in. Each viewer outside is a stream going up your line. Fritz's own model sits on the same graphics card.

## Design, stage 1: Plex, with Fritz as the finder

### C0. Tried on this PC first (S, with your say: it downloads and installs Plex)

A morning, before any code of his is written. Each answer picks a branch below.

1. **The quiet install.** Fetch today's installer from Plex's address, check it, run it with the three switches. See: does Windows ask once, does the server start by itself, does a browser open, who signed the file.
2. **The claim.** With your token from the PIN sign-in: does `POST /myplex/claim` claim the fresh server from this PC? If not, does opening the server's own claim page (`/myplex/launch`, what its tray opens) do it with the same browser sign-in?
3. **A library by API.** Which form the server takes: `POST /library/sections/all` as Plex's description has it, or `/library/sections` as python-plexapi sends it.
4. **The link.** Does the title's link open the film in a browser at home, for you and for a second account in your Plex Home? What does somebody with no access see?
5. **His servers, counted.** He says how many members each has.

It leaves Plex installed and signed in on your PC, which is where stage 1 wants it anyway.

### C1. The brain talks to the server (M)

- **A small client of his own, `plex_client.py`,** over the documented API alone, as `gw2_client.py` is for Guild Wars 2: identity, search, one title in full, a poster, libraries (list, make, scan), the account's state, updates.
  - Why not python-plexapi: he needs a dozen calls of the two hundred, it blocks, and half of what it adds is the undocumented plex.tv side this plan stays off. It is the reference to read while writing.
  - It names itself as Plex asks (`X-Plex-Product: Mister Fritz`, an identifier made once and kept) and asks for the API version it was written for.
  - It expects 503 while the server starts, a server that isn't running, and a token that was taken back, and says each in plain words.
  - Calls run off the event loop (`bot_adapters.run_blocking`), with short timeouts.
- **Settings:** `PLEX_ENABLED` (off), `PLEX_URL` (`http://127.0.0.1:32400`). Each with its line in `.env.example`, its README row and its place in `bring_over.py`.
- **The token is sealed** with `secret_box`, never in `.env`, and never in a log line or an error.
- **Tests** run against a stand-in server that answers as Plex's description says. Nothing in CI installs or reaches Plex.

### C2. He finds a film, for the people you named (M)

- **Who may ask, by server.** A table of his own: for each server, switched on or not, and the members named.
  - `/plex here` switches it on for this server (you alone). `/plex allow @member`, `/plex remove @member` and `/plex who` keep the list. A server can also be set to *everyone here*, which suits a small one.
  - Somebody not on the list who asks gets one line: that it is by invitation, and whom to ask.
  - You may ask anywhere he hears you, at the desk too.
  - A person's `/forget` takes them off every list.
- **A tool for the model, `find_to_watch`,** offered only where the asker may use it. It gives the model titles, years, kinds and lengths, and no descriptions: those are text from the internet (Plex takes them from film databases), and nothing he reads of that kind should be able to steer him.
- **`/watch <title>`,** with titles offered as you type, from the same search and for the same people. One command for both kinds: a title is looked up on Plex, a YouTube link gets plan 28's F40.
- **The card,** from the kit, with its plain twin:
  - the poster (fetched from the server and attached), title, year, length, rating, and a description cut short, placed by code and never read by the model;
  - a button **Open in Plex**, the title's link, with a line saying it opens for those with a share of the library;
  - a button **Watch together**, which answers only the presser with the steps: open it, *More*, *Watch Together*, pick who.
- **What he may show:** the libraries his setup made. A library you add in Plex yourself is his to search only once you tick it (C3).
- The card is seen by everybody in the channel it is posted in, on the list or not. Where he posts is your choice of channel.

### C3. Setup installs it and signs it in (L)

A section **Settings › Plex** in the desktop app, after Google, built as plan 25's was: rows that each do one thing and say what went wrong on the row.

1. **Install Plex Media Server.** Reads Plex's listing, shows the version and its 96 MB, fetches it from Plex with the transport that fetches his voice, checks size, hash and signer, and runs it. Windows asks its question; that is yours to answer. It waits until the server answers on 32400.
   - If the quiet install fails or C0 found it unfit: *Open Plex's download page*, and wait, as with Ollama.
   - A server that is already there is found and used. Nothing is installed twice.
2. **Sign in to Plex.** Opens Plex's approval page in your browser and waits. The token is sealed. The newer form with a key of his own, if the brain's packages can sign it; otherwise the older one.
3. **Claim the server.** As C0 found: by itself after the sign-in, or one more page of Plex's.
4. **Your films.** Pick the folder for films, and one for shows if you have any. He makes a library for each and scans. The row shows how many titles Plex found, which files it couldn't match, and how Plex wants files named.
5. **Where he may be asked.** His servers, each with its switch and its list of names (C2's table, seen here).

- **A status row** above them: running or not, version, signed in as whom, Plex Pass or not, an update waiting.
- **Nothing of Plex is in Fritz's installer.** It is fetched at your click, from Plex, at the version Plex names that day.
- **Uninstalling Fritz leaves Plex.** It is a program of its own with a library you may want. The row says how to remove it.
- **Run from the repository:** `python scripts/setup.py --plex` does the same in text.
- The steps the brain's Python runs for the desk keep `setup_steps.py`'s contract.

### C4. Kept well (S)

- **Updates.** Each night he asks the server whether Plex has a newer version. If so, his card on the desk says so, and *Update Plex* in Settings applies it. Never by itself: an update restarts the server, perhaps mid-film.
- **Not there.** Server stopped, PC asleep, signed out, token taken back: `/watch` and the tool say which, in a line, and what to do.
- **Diagnostics** gains a Plex line. Preflight says when Plex is switched on and nothing answers.

### C5. Film night (S to M)

- **With the events he already makes.** "Film night on Friday at 8, Alien" becomes a server event with the poster as its picture, and at eight he posts the card where it was asked.
- **Until stage 2 exists,** friends elsewhere watch the way that works today: you play it and share your screen in the voice channel. The card can say who is hosting and where.
- **At home,** the *Watch together* button's steps are all there is to it.

## Design, stage 2: the screening room in Discord (later, and only if C6 says yes)

### What it is

A button **Watch here** under his card. Whoever presses it in a voice channel gets the room, an Activity of his: the film, a clock everybody follows, and whoever started it holding play, pause and seek. Nobody needs Plex.

### C6. Ten seconds of film in a room (M, with your say: it opens a door to this PC for the trial)

A trial, with a clip of your own making and two accounts. It answers:

1. **Discord's gate.** Can a named tester open the Activity in the server of 25 or more? If not, the room lives in a small server of its own for film nights, which ten people fit in.
2. **The door.** Which way in from the internet is steady, free and narrow enough: Cloudflare Tunnel or Tailscale Funnel are the candidates. Neither was researched here, nor their terms on video.
3. **The stream.** Where the video comes from: Plex's own converter, asked by the room with your token; or ffmpeg, with Plex only as the catalogue; or Jellyfin beside Plex. The first is least work and sits worst with Plex's terms. ffmpeg isn't installed here.
4. **The numbers.** Time to first picture, drift between two viewers, what ten streams take of this line and this graphics card with his model loaded.
5. **Your call on the rules,** with all of the above in hand ([the rules](#the-rules)).

No to any of 1, 2 or 5 ends stage 2 there, and nothing else of it has been built.

### C7. The room's server (L)

A part of the brain with its own port and no other page on it: rooms by Discord's own instance of the Activity, one clock per room, a stream for each viewer. It knows who somebody is from Discord's sign-in for Activities, checked on our side, never from what the page says. It lets in only those on that server's list (C2). Stream addresses are signed and short-lived. Plex's token never leaves the brain.

### C8. The page (L)

The player, the clock, subtitles and sound of each viewer's own, and his look. It keeps step by nudging speed, and jumps only when far off.

### C9. Discord's side (M)

The **Watch here** button (`launch_activity`), offered only where the room can open and to those on the list. Settings › Plex gains the room: its switch, the door's state, and for each named person whether Discord has them as a tester yet. Adding a tester is done by you in Discord's Developer Portal; he can only say who is missing.

### C10. Made safe, and one real evening (M)

- The door serves the room's addresses and nothing else of the brain: not the panel, not the web chat, not the desk's socket.
- Limits on tries, on rooms and on streams. Everything let in or turned away goes in the audit log, by Discord ID, never by what was watched.
- A review of the whole of stage 2 by somebody who didn't write it, before any friend is let in.
- Then one film night with the ten, and what it taught.

## Slices

| Slice | What | Size | Needs |
|---|---|---|---|
| C0 | Install, claim, library and link tried on this PC | S | Your say (a download, an install) |
| C1 | The brain's client and settings | M | C0 |
| C2 | Who may ask; `find_to_watch`; `/watch`; the card | M | C1 |
| C3 | Settings › Plex: install, sign in, claim, library, lists | L | C0, C1 |
| C4 | Updates, being away, diagnostics | S | C3 |
| C5 | Film night with events; F40 under the same command | S to M | C2 |
| C6 | The room's trial | M | C2; your say (a door to this PC) |
| C7 to C10 | The room | L, L, M, M | C6 saying yes |

C1 and C2 can be tried by hand against the server C0 leaves, before C3's pages exist.

## Considered and not taken

1. **Starting Watch Together rooms for you through `together.plex.tv`.** It would put a room in each invited person's Plex app. It is undocumented, one call it leans on was withdrawn in 2026, Plex's terms forbid finding such things out, and your friends have no Plex accounts.
2. **A bot that plays the film into a voice channel.** Bots can't send video, and the programs that do run on a user's account, against Discord's rules.
3. **SyncLounge.** Barely kept alive, and every viewer needs Plex all the same.
4. **Running one of the young watch-party projects.** Each opens this PC to the internet with code that, by its own word, nobody has audited. They are worth reading before C7.
5. **Jellyfin in Plex's place.** No paywall, but accounts for everyone and no link either, and you asked for Plex. It stays a candidate for C6's stream.
6. **Carrying Plex's installer in Fritz's.** Plex's terms forbid it, and a carried copy would age past Plex's security fixes.
7. **Inviting people to your library by program.** Your answer, and the call isn't documented.
8. **Plex as a Windows service,** so it runs when nobody is signed in. Only by other people's wrappers, which break Plex's own updater.
9. **Letting the model read descriptions.** They are other people's words from the internet.
10. **Verifying the Activity with Discord.** It would force Public Bot on.
11. **python-plexapi as a dependency.** See C1.

## What this plan doesn't do

- Get films. He searches what is in your folders, and nothing here downloads, requests or records anything.
- Music, photos, live television.
- Plex accounts, shares or a Plex Home for other people.
- Remote Access for Plex's own apps. If you later give somebody a share, C4's status can grow a line for it; nothing here opens a port.
- Telegram and the web chat. `/watch` is Discord's and the desk's.

## Risks, ranked

1. **Stage 2 opens a door to this PC.** It is the one part where a mistake costs more than a broken feature. C6 decides, C10 reviews, and the door never reaches the rest of the brain.
2. **Stage 2 and the rules.** Outside what Plex documents; the film's own licence aside. Yours to decide at C6, not before.
3. **Plex changes under us.** It changed its prices, its apps and its sign-in in two years. Stage 1 uses only the published API, and the title link is the one borrowed form: if it stops opening, the card says "look for it in Plex" instead.
4. **The quiet install or the claim can't be done by a program.** Then each costs you one more click on a page of Plex's. C0 finds out before anything is built on it.
5. **The laptop.** Asleep or shut, there is no film. He says so. A film night is a reason for *keep awake*.
6. **Your library's titles are seen** by those you name, and by whoever reads the channel a card lands in.
7. **Titles as text.** A file's name becomes a title he reads. They are kept short and handed to the model as quoted data, as item names from Guild Wars 2 are.
8. **Discord's tester gate** may not open in the larger server. Then the room gets a small server of its own.

## Questions still open, with the defaults I'd take

1. **C0 downloads Plex's installer (96 MB) and installs it here.** No default: it waits for your word.
2. **Films only, or shows too?** Default: both, a library each.
3. **`/watch` for YouTube as well (plan 28's F40)?** Default: yes, the one command.
4. **The newer Plex sign-in or the older?** Default: the newer if his packages can sign it, else the older, which still works.
5. **A Plex Pass, and when.** Default: not for stage 1. C3 shows what it would add once the server runs, and the graphics card's help in converting is the first reason to want it.
6. **Where the room's video comes from, and which door.** Default: C6 decides, with the numbers.

## Decisions to record (proposed for `DECISIONS.md`, after plan 28's 79 to 86)

- **87.** Fritz never carries or mirrors Plex. Setup fetches the installer from Plex, at the owner's click, at the version Plex names that day.
- **88.** He uses Plex's published API and nothing else of Plex's: no rooms service, no invitations, no call found by taking something apart.
- **89.** What a library's descriptions say never reaches the model. Cards are placed by code.
- **90.** People may ask what is in the library only in a server the owner switched on, and only if named there, unless the owner set that server to everyone.
- **91.** The screening room is for named people in the owner's own servers. The app stays unverified and private.

## Sources (read 27 December 2026)

Plex:
- Watch Together returns: <https://forums.plex.tv/t/watch-together-is-back-what-else-did-we-ship-in-2026/947326> (15 December 2026)
- Watch Together's questions and answers: <https://support.plex.tv/articles/frequently-asked-questions-watch-together/> (25 February 2025)
- Remote playback's requirements: <https://support.plex.tv/articles/requirements-for-remote-playback-of-personal-media/> (10 April 2026)
- Plans and prices: <https://www.plex.tv/plans/>; the lifetime price: <https://forums.plex.tv/t/new-lifetime-plex-pass-pricing/938910> (18 May 2026)
- Terms of service: <https://www.plex.tv/about/privacy-legal/plex-terms-of-service/> (revised 30 October 2025)
- The server's API and sign-in: <https://developer.plex.tv/pms/> (version 1.2.5); its announcement: <https://www.plex.tv/blog/plex-pro-week-25-api-unlocked/> (22 September 2025)
- Downloads listing: <https://plex.tv/api/downloads/5.json>
- Claiming on Windows: <https://forums.plex.tv/t/new-claiming-requirement-for-windows/839096> (24 April 2023)
- Installing, the data folder, hidden settings, Remote Access and its troubles, Relay, naming files: the articles under <https://support.plex.tv/articles/>
- Plex's own Docker image, for how it claims a server: <https://github.com/plexinc/pms-docker>

Discord:
- How Activities work, and their network rules: <https://docs.discord.com/developers/activities/how-activities-work>, <https://docs.discord.com/developers/activities/development-guides/networking>
- Who can open an unverified Activity: <https://support-dev.discord.com/hc/en-us/articles/21204493235991-How-Can-Users-Discover-and-Play-My-Activity>
- Community guidelines, rule 14: <https://discord.com/guidelines>; copyright: <https://discord.com/safety/copyright-trademark-policy-explainer>
- discord.py's `launch_activity`: <https://discordpy.readthedocs.io/en/stable/interactions/api.html>

Others:
- python-plexapi: <https://github.com/pushingkarmaorg/python-plexapi>; its open request for Watch Together: <https://github.com/pkkid/python-plexapi/issues/502>
- The rooms service, as others found it: <https://gist.github.com/JonnyWong16/ad81a420e8f1f87fc0622d935520e410>; <https://github.com/pannal/plex-for-kodi/pull/300>
- SyncLounge: <https://github.com/synclounge/synclounge>
- Rooms in front of Plex: <https://github.com/playdarr/Playdarr>, <https://github.com/radbot44/uburoom>, <https://github.com/MonkeyGoneWIld/plex-discord-theater>
- The quiet install's switches: <https://silentinstallhq.com/plex-media-server-silent-install-how-to-guide/> (12 October 2025)

Not read, and said so above: Cloudflare's and Tailscale's terms, and anything that needs a running Plex. Plex's help pages refuse some automated reads; the two this plan rests on most (Watch Together's, and remote playback's) I read in a browser.
