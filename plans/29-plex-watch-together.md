# 29. Plex, and watching together

[← back to index](README.md) · [plan 19: one installer](19-one-installer.md) · [plan 25: Google in the installer](25-google-in-the-installer.md) · [plan 28: look and flair](28-look-and-flair.md) (F40, `/watch`) · [decisions](DECISIONS.md)

_Written 27 December 2026, from the tree at `e53cfe2`. The owner asked for research into something that installs a Plex server and Plex's Watch Together and ties both to Fritz, so that he can look for a video on the server and share a link that everyone can watch together. Two readers went through Plex's and Discord's documentation, forums and source: one for the server's install, sign-in and API, one for Watch Together and every other way to watch in step. I read the findings that decide the design again on Plex's and Discord's own pages. The owner answered seven questions that day, and added two points of their own ([Your answers](#your-answers))._

_A second round the same evening, by three more readers (the tree by then at `6ac49b5`), went into what the owner asked next: how best to share a Watch Together link in Discord, and then any other way of watching in step from a link. It changed the second half of this plan: a room at a link now comes before a room of our own inside Discord. Nothing here is built, and nothing was installed or downloaded to write it. The slices are C0 to C16 (C for cinema). Plan 14's build conventions hold: tests in scratch, one commit at a time, the owner's review before each push._

_The room inside Discord was written out on 28 December 2026, at the owner's asking, from Discord's developer pages. The room where a copy is fetched was written out the same day, with the film coming from the Plex server, from Plex's API description and the room site's source. The owner then asked whether a room could play straight from the Plex server, with no copy. It can, through him: [Straight from Plex, with no copy](#straight-from-plex-with-no-copy). That adds one slice, C16, which is built only if a trial passes._

_The owner then asked whether an app of its own, which Fritz talks to and which serves a link straight to the members of a server, would be worth building, and named the biggest win: friends watching from Plex at the film's native quality, not at what Discord can show. It is written out as stage 3, [the cinema](#design-stage-3-the-cinema-an-app-of-its-own-at-a-link), with slices C17 to C25. The room inside Discord became stage 4._

_The owner's line sends 460 Mbps, by their own word that day. That carries ten friends at the original for every kind of film but a 4K disc's own picture, so the cinema's door became a free choice: [What your line has to carry](#what-your-line-has-to-carry). Asked which door, the owner chose a forwarded port._

_The owner then asked whether those links can be kept to specific Discord users, so that nobody else can get into their network. They were kept to them already, by Discord's sign-in. What the wish adds is written into the door: it answers nobody without that evening's link, and the programs behind it are boxed in as far as Windows allows. [Who and what the door lets in](#who-and-what-the-door-lets-in) says it in one place, with what a forwarded port can't take away._

_C0 was tried on the owner's PC the same day, with their word for the download and the install: [What C0 found](#what-c0-found-28-december-2026). It settles the install, the claim, the library and Plex's own stream. What needs a second person, a phone or the owner's own films is still open there._

_C17 was tried the same day, with their word for ffmpeg: [What C17 found](#what-c17-found-28-december-2026). It says yes to the cinema. The phones, the real sign-in and the owner's own films are still open there._

---

## The short version

- **What was asked for, as worded, doesn't exist.** Plex's Watch Together has no link. A session is started by hand inside a Plex app, with friends picked from a list. Every viewer needs a Plex account, has to be the host's Plex friend, and needs a share of the library. The apps Plex brought back in December 2026 add no link either, and Plex offers no public link to a film.
- **Your friends use only Discord,** so Plex's own Watch Together can serve the people in your home and nobody else you named.
- **A link that everybody can press does exist, outside Plex.** Watch-party sites make a room at a plain address: no account, nothing to install, play in step. A program can make such a room and post its link.
- **So the plan has four stages.**
  - **Stage 1 (C0 to C5): Plex, with Fritz as finder and usher.** His setup installs Plex Media Server on this PC, signs it in and makes its library. Asked for a film in a server, he posts a card with a button that opens it in Plex. For friends elsewhere, from the first day: you share your screen in a voice channel, and he posts a button that takes people there the moment you start. Nothing on this PC is opened to the internet.
  - **Stage 2 (C6 to C9): a room at a link.** He makes a room at a watch-party site and posts its link to the people you named. Either your browser sends the film, which opens nothing on this PC, or each friend's browser fetches a copy he made beforehand, which is sharper. He makes that copy from the file your Plex server names. The door I'd take for it is a small rented server that holds it for the evening, so that this PC serves nothing. A trial by hand (C6) picks. A third source is kept in reserve (C16): the room plays Plex's own stream through him as the film runs, with no copy and no wait, while this PC serves for the evening. It wants your Plex Pass, and C0 tries it first. With the cinema planned, only the trial by hand is still on the main road.
  - **Stage 3 (C17 to C25): the cinema, an app of our own at a link.** A program of its own beside Fritz. He tells it the film and who may come, and posts its link to the people you named. Each friend signs in with Discord once, in a browser, and gets the film itself: the picture as it is in your Plex file wherever their device can play it, 4K and HDR included, and a 1080p made from it where it can't. Everybody is in step. It holds none of Fritz's keys and none of Plex's. What limits the picture is your line, not Discord, and at 460 Mbps yours carries ten friends at the original for all but a 4K disc's own picture. Its door is one port forwarded on your router, by your choice, open only while an evening is. It answers nobody without that evening's link, and hands the film only to the people you named. A trial (C17) comes first, and it opens nothing.
  - **Stage 4 (C10 to C15): the same room inside Discord.** A button under his card opens the film over the voice channel, for the people you named and nobody else. Only if that is still wanted after the cinema. With the cinema built it is a frame around the same page, and it begins with a trial that can end it.
- **Access is by name, in each server.** You switch Plex on for a server and name who may ask there, about ten people in the larger one. A room's link goes into a private thread with those people.
- **Money.** Stage 1 costs nothing. Stage 2 costs between nothing and about $6 a month. The cinema costs nothing each month with the forwarded port you chose. A rented server in front of it would be $4 to $12. A Plex Pass ($6.99 a month, $69.99 a year) buys watching from outside the home in Plex's apps for everybody you share with, and the graphics card's help in converting video. A lifetime pass has cost $749.99 since July 2026.
- **One correction to what I told you while asking:** Plex's Remote Watch Pass is $2.99 a month, not $1.99. That was its launch price.

## Your answers

Asked and answered on 27 December 2026.

| Question | Your answer | What it does to the plan |
|---|---|---|
| Do you already run a Plex server? | No, new to Plex | Setup installs the server here and makes the library (C3). |
| Do you have a Plex Pass? | No, but I'd get one | Nothing in stage 1 needs it at home. C3 shows whether the account has one, and what it would add. |
| Who would watch with you? | People in my home, and friends with Discord only | Plex's own Watch Together serves the home. The friends need a shared screen, or a room at a link. |
| Which way should the plan go? | Plex first, Discord room later | Stages in that order, each built only if you still want it then. |
| Who may ask him what is in the library? | People in my servers | Asked in a server, not in private messages with others. Narrowed by the row after next. |
| How big are the servers? | One has 25 or more | Discord's limit on unverified Activities bites there (see [Discord's side](#discords-side)). A room at a link isn't touched by it. |
| Should he help invite people to your Plex library? | No, leave it out | No invitations, and no undocumented call to plex.tv. |
| *(yours, unasked)* | Allow individuals per server: the large one has over 25, about 10 would be allowed | Access is a list of named people for each server (C2). A room's link goes to them alone (C9). |
| *(yours, later that day)* | Open to ways other than Plex's Watch Together | Stage 2 became the smallest thing that gives your friends a link. The room inside Discord moved last. |
| *(yours, on 28 December)* | The biggest win: friends streaming from Plex at native quality, not at what Discord is capable of | Stage 3 became the cinema: an app of its own that sends the film's own picture. The made copy and the shared screen became the fallbacks. |
| How fast does your line send? *(asked on 28 December)* | 460 Mbps | Ten can watch the original straight from this PC, for all but a 4K disc's own picture. The rented server is no longer needed for the line's sake. |
| Which door for the cinema? *(asked on 28 December)* | Forwarded port | One port on your router, to a web server on this PC that runs only while an evening is open. Nothing to pay each month. Your friends' devices learn your home's address. The rented server stays written, as the door not taken. |
| *(yours, on 28 December)* | Can these links be kept to specific Discord users? Nobody else should be able to get into my network | They were already: Discord says who is pressing, and only the people you named get the film. Added for the network: the door answers nobody without that evening's link, and the two programs behind it are boxed in, as far as Windows allows, which is untried. One thing a forwarded port can't give: the web server on this PC still reads a stranger's knock before it turns it away. |

## What there is now (read from `e53cfe2`)

- **Nothing for Plex.** No setting, module or page names it.
- **`/watch` is an idea, not a command.** Plan 28's F40 is a YouTube link with a button that opens Discord's own Watch Together (a plain link to that Activity, tried by the owner on 26 December). It isn't built. Discord's Watch Together plays YouTube only.
- **How his setup gets other programs today.** Ollama: Settings opens Ollama's download page and waits until it answers (`setup.rs`). Google's parts, his voice and his hearing: fetched on a click, each file checked by its hash, into a folder of their own (plans 19 and 25, `voice_fetch.rs`). Steps that the brain's Python runs for the desk keep one contract: JSON in, JSON lines out, `done` or `failed` (`setup_steps.py`).
- **Optional parts are switches.** `GW2_ENABLED`, `GOOGLE_MCP_ENABLED`, `RELAY_AGENT_TOOL_ENABLED`. Every setting needs a line in `.env.example`, a row in the README and a place in `bring_over.py`'s lists; tests hold all three.
- **Secrets are sealed, not written as text.** `secret_box.py` seals the Guild Wars 2 keys with Windows' own protection.
- **Tools go by place.** Polls and events are offered to the model only in a server channel (`discord_polls.Here`). His cards on Discord come from one kit, each with a plain twin for phones (`discord_cards.py`). He already makes server events (`discord_events.py`).
- **He already hears who is in a voice channel.** He asks Discord for voice states and acts on them (`on_voice_state_update`, `bot_commands.py`). A voice state says whether its member is sharing their screen.
- **He has small clients of his own** for outside services (`gw2_client.py`), tried against stand-ins, with no network in the tests.
- **discord.py is 2.7.1,** which can answer a button by opening an Activity (`launch_activity`, new in 2.6).
- **ffmpeg isn't on this PC.** His log says so at every start. Stage 2's sharper kind needs it, and so does the cinema.
- **The brain already serves pages** (the admin panel and the web chat, on uvicorn and starlette) and a WebSocket for the desk.

## What the research found

Each line says how sure it is. **(Plex)** or **(Discord)** means their own page. **(its own)** means that service's or project's own page or source. **(reported)** means users or other projects say so and nobody official does. **(untried)** means it has to be seen on a real install. All were read on 27 December 2026. Of the second round I read these again myself: Cloudflare's terms on video, Discord's limits on a shared screen, WatchParty's and Watch2Gether's ways of making a room, the Plex employee's words, and Discord's rule for buttons that open an Activity.

### Watch Together today

- It is back. Plex took it out of its new apps in 2025 and returned it on 15 December 2026: phones, Android TV, Apple TV and Fire TV from version 2026.24.0, Roku "coming soon", beside Plex Web, Plex Desktop and Plex HTPC, which never lost it. **(Plex)**
- The feature itself is free. **(Plex**, a page last changed in February 2025**)**
- It plays your own films and episodes, and Plex's free catalogue. Pausing or seeking moves everybody. Subtitles and audio are each viewer's own. A session's row goes after three hours. **(Plex)**
- Nobody can be invited once a session has started, by Plex's page. Two third-party clients say otherwise. **(sources disagree)**
- Every viewer is a Plex friend of the host and has the library shared. Friendship alone isn't enough. **(Plex)**
- There is no number for how many can join: it is what the PC and the line can serve at once. **(Plex)**
- An invited phone gets a notification from Plex, and tapping it is said to open the session's lobby. Televisions get none. **(reported;** Plex's page on it refused a second read**)**
- Since the return, some invitations don't show on the invited person's Home screen. Unresolved on 16 December. **(reported**, Plex's forum**)**
- A Plex employee, 16 December 2026: a room needs two accounts to start, and the team is "going through the other Watch Together feature requests". **(Plex's forum)**

### No link, and no documented way to start one

- No link, deep link, code or address joins a session. An invitation appears as a row inside the invited person's Plex app. **(not found anywhere)**
- The apps that returned in December add no link, code or share sheet: release notes 2026.24.0 to the 2027.0.0 beta. **(Plex's forum)**
- A request to "send a link or a code" was closed in 2022 as previously rejected. **(Plex's forum)**
- Nobody has published the address of a lobby. Those who studied the rooms service say it has no address to share, and that a room refuses an account that wasn't invited. **(reported)**
- Plex's music app got rooms with a link on 25 December 2026: "send the link to whoever you like". Nothing of the kind is announced for video. **(Plex's forum)**
- Plex's published API (developer.plex.tv, 218 paths, since September 2025) has nothing for Watch Together, friends, invitations or sharing. **(Plex)**
- Plex has no public or guest link to a film in a personal library. People have asked since 2018. **(reported)**
- An undocumented service does exist (`together.plex.tv`). Three hobby clients drove it in late 2026, and a Discord bot (Mazi, 2022 to 2024) made rooms with it for members who had each tied a Plex account to the bot. See [not taken](#considered-and-not-taken), 1.

### A link to one title

- `https://app.plex.tv/desktop/#!/server/<the server's id>/details?key=%2Flibrary%2Fmetadata%2F<the title's key>` opens that title's page in Plex's web app, for a signed-in account that has the library. It is the form python-plexapi builds, not one Plex documents. **(reported)**
- It opens a browser, never the phone app: `app.plex.tv` publishes no list of links for its apps. **(Plex's own files)**
- `https://watch.plex.tv/` and `https://watch.plex.tv/movie/<slug>` are on the list Plex publishes for its phone apps, so they open the app. The film's page there is Plex's catalogue page, with a picture when posted in Discord. On an iPhone it is reported to offer playing from your server. **(Plex's own files; reported)**
- Discord's app on an iPhone is reported not to hand a link on to another app. **(untried)**
- What somebody without access sees: not written anywhere. Expect Plex's sign-in. **(untried)**
- The Share button in Plex's apps gives a link to Plex's own catalogue page for the film, not to your copy. **(reported)**
- `plex://` can't be a button or a link in a message: Discord takes http, https and discord. **(reported;** Discord's page lists no schemes**)**
- An event's location holds 100 characters. **(Discord)** The title's link is about 120; a `watch.plex.tv` film link usually fits.

### What a message in Discord can do for a Plex session

By how few taps the invited person has, fewest first:

1. **A ping at the moment you invite.** Plex's own notification on their phone is the one-tap way in. His part is the ping that makes them look.
2. **A button that opens Plex:** `https://watch.plex.tv/` on a phone, `https://app.plex.tv/desktop/` on a computer. Then Home, the Watch Together row, Join.
3. **Words,** for somebody on a television.

- He can know a film is playing. The server lists who is playing what at the moment (`GET /status/sessions`). **(Plex)** It doesn't say whether that is a Watch Together session. Several people on one title at once is the sign. **(my reading; untried)**
- Plex tells nobody outside that a session began: no webhook, and nothing in Tautulli. **(reported)**

### Money

- Since 29 April 2025, watching your own video from outside the home network needs a pass: the server's owner has a Plex Pass (then everybody they share with watches free), or the viewer has a Plex Pass or a Remote Watch Pass. **(Plex)**
- That holds in the web app too, both app.plex.tv and the one the server carries. **(Plex)** So a link handed to a friend elsewhere plays only if somebody pays.
- Inside the home network it is free. "Home" means the app reaches the server on the same subnet. A VPN counts as outside. **(Plex)**
- Plex Pass: $6.99 a month, $69.99 a year, a five-year one, and $749.99 for life since 1 July 2026. Remote Watch Pass: $2.99 a month. **(Plex)**
- Plex Pass only: the graphics card converting video, downloads, skipping intros, limits on what a share may see. **(Plex)**
- Relay, Plex's fallback when the server can't be reached directly, is capped at 2 Mbps and still needs a pass. **(Plex)**

### Installing it, and signing it in

- The current installer is named by `https://plex.tv/api/downloads/5.json`, with no sign-in: today 1.43.6.11212 of 23 November 2026, 64-bit, 96 MB. winget knows it as `Plex.PlexMediaServer`. **(Plex)**
- The hash Plex publishes for it is SHA-1. **(Plex)** That is weak, so C3 also checks who signed the file. winget's entry has a SHA-256 for the same file. **(tried in C0)**
- It is an Inno Setup installer for the whole machine, and it raises itself: Windows asks its question (UAC) once, whatever switch is given. **(Plex's packaging; reported)**
- Plex documents no quiet install. `/VERYSILENT /SUPPRESSMSGBOXES /NORESTART` works, and the server starts by itself afterwards. **(tried in C0)**
- Once installed it is a tray program of the signed-in Windows user, not a service: it runs only while you are signed in. Its data is in `%LOCALAPPDATA%\Plex Media Server`, its settings in the registry under `HKCU\Software\Plex, Inc.\Plex Media Server`, its port is 32400. **(Plex)**
- `GET http://127.0.0.1:32400/identity` needs no token and says which server it is, its version and whether it is claimed. While starting, the server answers everything with 503. **(Plex)**
- **A fresh Windows server must be claimed for a Plex account before it is of any use,** even at home (since 1.32.2). Plex's way: its tray's *Open Plex…*, then signing in at plex.tv in a browser. **(Plex)** One sign-in by you, in your browser, can't be avoided.
- Whether a program can make that claim for you, with a four-minute claim token, was not confirmed: Windows users reported it working in September 2025, a Mac user got refused in March 2026. Here it was refused, and Plex's own page did it. **(tried in C0)**
- A program gets your account's token the documented way: it asks plex.tv for a PIN, opens `app.plex.tv/auth` in your browser, and waits until you approve. Plex recommends a newer form with a key of the program's own and seven-day tokens. The older one still works, with no end announced. **(Plex)**
- After the claim, everything has a documented call: making a library for a folder, scanning it, searching, reading settings, checking for and applying updates. Plex's own setup wizard isn't needed. **(Plex's API; library, scan, search and settings tried in C0)**
- Plex said in December 2026 that anybody on 1.43.5 or older should update, for security fixes. So setup always takes the version the listing names, never one of ours. **(Plex)**

### Searching

- `GET /hubs/search?query=…` searches every library, forgives spelling (though not two letters swapped in *Sintel*, in C0), matches parts of words and is built to be called as somebody types. A result has its key, title, year, kind, summary, length and the path of its poster. **(Plex)**
- A title in full names the file it is on disk, and the title's short name in Plex's catalogue (`slug`). **(Plex)**
- A poster is a path on your server that needs your token, so it can't be linked in a message. It has to be fetched and sent as a file.
- python-plexapi (4.18.3, September 2026, BSD-3-Clause, alive) wraps all of this, and the undocumented plex.tv calls as well. It is unofficial and blocking.
- Plex matches films by how the files are named: `Movies\Alien (1979)\Alien (1979).mkv`, `TV Shows\Show (2001)\Season 01\Show (2001) - s01e01.mkv`. Films and shows want a library each. **(Plex)**

### Reaching the server from outside

- Remote Access needs the server signed in, and a way in: the router opens a port by itself (UPnP), or you forward one to 32400. **(Plex)**
- Behind a provider's shared address (carrier-grade NAT) no forwarded port works. Only Relay does, at 2 Mbps. **(Plex)**
- The server says which of these is the case (`GET /myplex/account`), in words a program can read. **(Plex)**
- Stage 1 needs none of it.

### Sharing your screen

- Everybody can share at 720p and 30 frames a second. Nitro goes up to 4K at 60. At most 50 people watch one stream. **(Discord)**
- A boosted server raises it for everybody in it: 720p at 60 frames at level 1, 1080p at 60 at level 2. Nitro, at $9.99 a month, brings two boosts, which is level 1. **(reported** from Discord's pages**)**
- Sharing an application's window sends that application's sound alone. Sharing the whole screen sends every sound. **(reported)**
- Your line sends one stream however many watch, because Discord passes it on. Sound and subtitles are one choice for all.
- A black picture usually goes with Discord's or the player's hardware acceleration switched the other way. A screen in HDR looks washed out to the viewers. **(reported)**
- How well it looks on a phone isn't written anywhere. **(untried)**
- A bot is told who is sharing a screen (`VoiceState.self_stream`). **(discord.py)** A voice channel has an ordinary `https://discord.com/channels/…` address, which a button can hold.

### Rooms that open from a link

A film reaches the people in a room in one of two ways that matter here. Either **the host's browser sends it** as a live picture, and this PC serves nothing. Or **each viewer's browser fetches it** from an address, so something on the internet has to hold a copy that browsers can play.

- **WatchParty** (watchparty.me; MIT, one author, changes up to 19 December 2026):
  - Viewers need no account and install nothing. **(its own)**
  - Its own Discord bot makes a room with one call, `POST https://backend.watchparty.me/createRoom`, with a video's address if wanted, and answers with the link. No key. It isn't offered as an API to others. **(its source; untried from another program)**
  - **File:** the host picks a file in the browser and the browser sends it. Free: straight to each viewer, 5 Mbps of upload for each, about five viewers. Plus, at $5 a month: through their relay, 5 Mbps in all, "100+" viewers, about three seconds behind. A tick box converts in the browser what browsers can't play. **(its source)** How it copes with HEVC, DTS or several sound tracks: **(untried)**.
  - **URL:** a file or an HLS address. Each viewer's browser fetches it. Play, pause and seek are shared, and anybody in the room may use them unless the owner signs in and locks the room. **(its source)**
  - The call that makes a room takes one address, or a list of up to 25. A room holds one subtitle file for everybody. A room's owner, signed in, can put a password on it. **(its source**, read 28 December**)**
  - Its terms end accounts for "sharing illegal or infringing content". It says it keeps no record of what rooms played. **(its own)**
  - It can be run on one's own machine too.
- **Watch2Gether** (w2g.tv): the one documented way for a program to make a room, with the key of a free account and an address to load. **(its own)** A direct address has to be HTTPS and end in .mp4, .webm, .m3u8 or .mpd. No subtitles. Free rooms carry advertising. **(its staff's posts, 2021 to 2024)**
- **OpenTogetherTube** (AGPL, 0.15.0 in June 2026, changes up to 26 December): rooms by API with no key, on its own site or run oneself. It plays MP4, HLS and DASH, and a list of its own that allows subtitles. Its server has to reach the address. Using its site from a program isn't promised. **(its repository)**
- **A front end on this PC,** with a second media server behind it: emby-watchparty (Jellyfin or Emby; guests join by a code with only a name; MIT, 67 stars, 3.1.0 in November 2026) and guest-link plugins for Jellyfin that are weeks old. Each wants Jellyfin or Emby beside Plex, and a door to this PC. **(their own)**
- **Kosmi:** rooms at a link, guests without accounts, local files. No way for a program to make one was found, so it is by hand only. **(its own)**
- **Hyperbeam:** a rented browser in the cloud that everybody sees: 10,000 minutes a month free, then $0.007 a minute for each person. The film still has to be served to it. **(its own)**
- **These don't fit:** Syncplay (everybody needs the file), Teleparty, Scener and Metastream (for streaming sites), Rave (an app and an account), CyTube and SyncTube (no room per film, no conversion), Jellyfin's SyncPlay by itself (accounts, and no link).
- **Nobody offers a verified Activity that plays one's own file inside Discord.** And a bot's button opens only that bot's own Activity. **(none found; Discord)**

### How a copy of the film leaves this PC

Only the sharper kind of room, and a room of our own, need this.

- **Plex names the file.** For each title its API gives the versions, each version's files with their path on the server's disk, and each file's picture, sound tracks and subtitles. It hands a file over on request, and text subtitles in another format. **(Plex)**
- **What every browser plays:** H.264 picture at 8 bits with stereo AAC sound, cut into pieces (HLS). HEVC, 10-bit picture, AC-3 and DTS sound and MKV files don't play everywhere. Text subtitles go along as a file of their own. Subtitles that are pictures have to be drawn into the film. **(reported**, from the browser makers' tables**)**
- **One conversion serves everybody.** Converted once, all viewers fetch the same pieces, so ten cost what one does. A media server converts once for each viewer: Jellyfin by design. Plex's description doesn't say, and one project shares a single Plex conversion among a whole room. **(Jellyfin's source; Plex; Playdarr's source)**
- **ffmpeg does the converting.** Builds for Windows are linked from ffmpeg.org (gyan.dev's, under the GPL; winget `Gyan.FFmpeg`). Like Plex's installer it would be fetched at setup and never carried. **(ffmpeg.org;** the reading on carrying is mine**)**
- **What it costs this laptop:** its card is reported to convert 1080p many times faster than it plays, so a two-hour film takes about ten minutes for each quality. Done before the evening, nothing runs beside his model during the film. Memory beside his model: **(untried)**.
- **Size:** two qualities, 1080p at 5 Mbps and 720p at 2.5, come to about 7 GB for two hours.
- **Your line.** Ten viewers take about 33 Mbps of upload at 720p and about 67 at 1080p, with a quarter of the line left free. Fibre carries both. Ordinary cable, at 36 to 48 Mbps up, carries ten at 720p only. Older cable and fixed wireless carry three to six. **(2026 reports, second-hand)** Your own line's speed isn't known here.
- **Doors, from the internet to the copy:**
  - **Cloudflare Tunnel, free: not for the film.** Cloudflare's terms want its paid services for video, its help page says a tunnel's public address falls under them, and it may limit or redirect what breaks them. **(Cloudflare)** It remains fine for a page and for the messages that keep people in step. The first version of this plan named it as a candidate, wrongly.
  - **A small rented server that holds the copy.** This PC sends the copy to it once, and the friends fetch from it. $4 to $6 a month, a steady address, your home address hidden, and your line sends the film once however many watch. **(the hosts' own pages)** A web server such as Caddy gets and renews its own certificate, and can ask another server whether a request may pass. **(Caddy)**
  - **The copy uploaded for the evening,** so this PC serves nothing. Cloudflare's R2 charges nothing for traffic and stores 10 GB free, and needs a domain of yours. **(Cloudflare)** Every host of this kind requires that you hold the rights to what you put there. **(their terms)**
  - **A port forwarded on your router,** with a certificate. Free, shows your home address, and can't work behind a provider's shared address.
  - **Tailscale Funnel:** free, a steady name, no guard, and a speed limit it doesn't state; one user reports about 1 Mbps. **(its own; reported)**
  - **ngrok:** 1 GB a month free, with a warning page in front. Paid, an evening comes to about $12 to $15. **(its own)**
- **Discord's proxy,** which a room inside Discord would pass through: no limit on size or speed for video is written, and no report was found either way. **(Discord; not found)**

### The stream Plex itself makes

What a room would be handed if no copy were made. Read on 28 December 2026.

- **Plex's API starts its converter for any player.** One documented call starts a conversion and answers with the film as a list of pieces, the form the room sites take. Its settings name the size, the bit rate, where in the film to begin, and what to do with subtitles, drawing them into the picture included. **(Plex)**
- **A key can ride in the address.** Everything a request to the server must carry, its token too, may be sent as part of the address. **(Plex)** python-plexapi builds such an address, and its documentation says outside players such as VLC can use it. **(python-plexapi)**
- **The only temporary key is a whole one.** Plex's API makes a token that lasts up to 48 hours and reaches whatever the asker's own token reaches. Its only scope is `all`. **(Plex)** Made from yours, it opens every library and the server's settings.
- **The server's secure address names where it stands.** Each server gets a name under `plex.direct` that begins with the IP address it is reached at. **(Filippo Valsorda, 2015)**
- **The server answers pages of other sites.** In 2020 it told browsers by default that any site may ask it. **(Tenable)** Today it still does when the request carries a key. **(tried in C0)**
- **A conversion has to be kept alive.** Plex's description says a player must report where it is, at every change and about every ten seconds otherwise. **(Plex)** Playdarr reports to Plex every three seconds for as long as a room plays, and notes that Jellyfin and Emby don't need it. **(its source)** Fetching pieces is enough; a conversion nobody asks anything of ends after 180 seconds. **(tried in C0)**
- **One conversion can serve a room.** Playdarr starts Plex's converter once for a room and hands the same list to everybody who comes after. Asking Plex again would start the conversion over and throw the others out, its source says. A jump in the film starts it afresh from the new place. It asks for 1080p at up to 8 Mbps, one quality for all. It takes Plex's key out of the lists it passes on, and passes on nothing but a film's pieces. **(its source)** Plex's own description says nothing about sharing a conversion. Two players shared one here. **(tried in C0)**
- **Another does without Plex's converter.** Movie Night takes the file from Plex and cuts its own pieces with ffmpeg, once for all viewers and by design never once for each. **(its own)** That is this plan's copy, made as the film plays.
- **Without a Plex Pass,** Plex's converter works on the processor alone. The graphics card's help is a pass function. **(Plex)**
- **Ending a conversion.** The call these projects use to stop one isn't in Plex's published list. The published one ends a playback session. **(Plex)** It wants a Plex Pass, and the other doesn't. **(tried in C0)**
- **Which sound track.** The call that starts a conversion takes no sound track. Plex has a call that marks a title's chosen track for the account that asks. **(Plex)** Whether the converter follows that mark for a player of ours: **(untried)**.

### Native quality in a browser

What the cinema of stage 3 rests on. Read on 28 December 2026.

- **Which browsers play HEVC,** the picture most 4K and HDR films are stored in. Safari and iPhones do. Chrome since version 107 does on Macs and Android phones, and on Windows where the hardware decodes it. Edge does where the hardware decodes it, with Microsoft's HEVC extension from its Store. Firefox does since version 137, where the hardware decodes it. **(caniuse)** H.264 plays everywhere. **(reported)**
- **No browser on a computer plays Dolby Digital or Digital Plus sound:** not Chrome, Edge, Firefox or Safari. iPhones claim to. **(caniuse)** AAC sound plays everywhere and can keep 5.1. **(reported)**
- **The player.** hls.js hands pieces of the newer kind (fragmented MP4) to the browser as they are. It lists HEVC, AV1 and Dolby Vision pictures, and AC-3, E-AC-3 and FLAC sound, each only where the browser itself can play it. It offers a choice of sound tracks, and text subtitles. **(hls.js)**
- **ffmpeg cuts a film into such pieces without re-making the picture.** Its output for films in pieces has the fragmented MP4 kind, and a kind of list that only grows, so a film can be played while it is still being cut. **(ffmpeg)**
- **How wide films are.** A Blu-ray's picture may take up to 40 Mbps. A 4K Blu-ray may run at up to 72 to 144 Mbps, by the disc's size. Netflix asks 5 Mbps of a line for 1080p and 15 for 4K. **(Wikipedia; Netflix)**
- **Discord tells an application who somebody is, with no secret.** Any application may exchange a sign-in code without one, if the request carries a proof made for that sign-in (PKCE). The scope `identify` gives who they are and no e-mail. A value the application made comes back with the answer, against forged requests, and the address Discord returns to has to be registered for the application. **(Discord)**
- **A key that can only hold a line open.** OpenSSH's server can limit a key to listening on one named port, with everything else switched off. **(OpenBSD's manual)**
- **A certificate through one port.** Caddy proves to the certificate's maker that a name is ours over port 443 alone, or over port 80, and one of the two has to be reachable from outside. A name that has a certificate is public knowledge. On Windows the firewall may want a rule before anything from outside gets in. **(Caddy)**
- **Turning a stranger away with nothing.** Caddy can close a connection with no answer at all, for every request its settings don't name: by its path, or by a value in its address. Its own control address can be switched off. **(Caddy)**
- **A web server in front** can ask another server about each request before it answers: Caddy's `forward_auth`, and nginx's `auth_request`, which isn't in every build of it. nginx can keep what it has passed on, and ask for each piece once however many want it. **(Caddy; nginx)**
- **What a rented server allows.** DigitalOcean's sizes: $4 a month with 10 GB of disk and 500 GB of traffic, $6 with 25 GB and 1,000 GB, $12 with 50 GB and 2,000 GB. Hetzner bills traffic beyond what a server includes, and its own example names 20 TB included. **(their pages)**
- **Movie Night** offers the film untouched as a choice of its own, beside the pictures it makes. **(its README)**

### Discord's side

- Discord's own Watch Together is YouTube only. **(Discord)**
- A bot can't send video into a voice channel. The programs that do it run on a user's account, which Discord's guidelines forbid (rule 14, in force since 29 September 2025). **(Discord)**
- An Activity is a web page of ours in a frame inside Discord, on desktop, phone and web. A button under a bot's message can open it, and only its own: "the Activity associated with the app". **(Discord)**
- All of an Activity's traffic goes through Discord's proxy, to hosts named in the Developer Portal. Ordinary web requests and WebSockets work. WebRTC doesn't. So video has to be plain HTTPS from a steady host the internet can reach. **(Discord)**
- **An unverified Activity "can only be launched in servers with fewer than 25 members".** The same page gives two ways to let people in before that: members of the developer team, and **up to 50 App Testers**. A tester has to be your Discord friend, accepts an invitation by e-mail, and may have to switch on *Application Test Mode* with the app's ID. **(Discord)**
- Whether a tester can open it in a server of 25 or more isn't said in so many words. **(untried)**
- Verifying the app would lift the limit. It needs your identity, and **a verified app can't switch Public Bot off (Discord)**, which Fritz warns about at every start. So verifying is out.
- Discord's proxy hides each user's address from the Activity's server. **(Discord)**
- A server can ask Discord, with the bot's token, who is in a running Activity and in which channel. Discord offers it for locking an Activity down. **(Discord)**
- Discord's proxy can sign each request with the user who made it, to be checked with the application's public key. It calls this proxy authentication, and it is in beta. **(Discord)**
- Switching Activities on adds a *Launch* command to Discord's App Launcher. The app may answer it itself. **(Discord)**
- Discord's kit rewrites the addresses of requests a page makes, not of those a video element makes by itself. **(Discord)**

### What others have built

- **SyncLounge** (MIT) gave Plex rooms with a short link. Its last release is from December 2024, its hosted site is gone, and every viewer signs in with Plex anyway.
- **Rooms in front of Plex, in a browser or as a Discord Activity:** Playdarr, uburoom, Plex Discord Theater, drocsid, movie-night. All are months old with next to no users, most say of themselves that they were written by a model and never audited, and each wants a door from the internet to the PC. They show the shape works: the room asks the media server for a stream with one credential and hands it to people who never sign in to Plex.
- **A Discord bot with a player of its own** for a folder of films (howwedoit2112/watchparty; MIT, September 2026, no users yet): one link, converting on the graphics card, no accounts for viewers. A design to read, not a part to depend on.
- **Jellyfin's SyncPlay** has no paywall, but needs an account on the server for each viewer and has no link either.

### The rules

- **Plex's terms** (revised 30 October 2025, read in full where quoted):
  - Nobody may distribute "all or part of the Plex Solution". So Fritz never carries Plex's installer: setup fetches it from Plex.
  - Software that calls the server is expected ("Interfacing Software"). Its maker answers for it.
  - No taking apart or reverse-engineering.
  - No "replicating any exclusive Plex Pass functionality", and none without a valid pass. No service that "performs substantially the same functionality".
  - Others may use your Plex as "Authorized Users", which the terms define as immediate family. Plex's help pages say family and close personal friends.
- **Discord:** nothing forbids showing video, by a shared screen or an Activity. Its copyright page forbids giving "unauthorized access to copyrighted material, including through live-streams".
- **Watch-party sites and hosts:** each forbids infringing material, and each host wants you to hold the rights to what you upload.
- **My reading, not a lawyer's.** Stage 1 is what Plex built its API for. In stage 2 Plex is only the catalogue: he reads from it which file a title is, and the copy is made from your file by ffmpeg, not by Plex's converter. That keeps clear of the lines on Plex Pass functions. The straight road (C16) is another matter. There Plex's converter serves people who have no Plex account, and a go-between on this PC looks to Plex like a player at home, though Plex charges for watching from outside it. I would build that road only with your Plex Pass in place. Whether showing a given film to friends is allowed is a matter of that film's licence, whatever the tool: a shared screen, a room at a link and a room of our own stand the same there. That call is yours.

## The ways, side by side

For ten friends who have Discord and nothing else, and for people who do have Plex.

| Way | A friend needs | A friend does | Picture | Opens this PC | Cost | To build |
|---|---|---|---|---|---|---|
| Plex's Watch Together, with his ping | A Plex account, your friendship, a share of the library. Away from home: your Plex Pass. | Taps Plex's notification, or opens Plex and the row | The file itself; own subtitles and sound | Only as Plex's own remote access | Nothing at home | Small (C5) |
| You share your screen, he ushers | Discord | Presses his button, then *Watch stream* | 720p at 30 frames; more with Nitro or boosts; your subtitles | No | Nothing; Nitro $9.99 a month for more | Small (C5) |
| A room at a link, your browser sends | A browser | Presses the link | Made anew by your browser, about 5 Mbps; a live picture, yours to pause | No | Nothing up to about five viewers; $5 a month beyond | Small to medium (C6, C9) |
| A room at a link, a copy fetched | A browser | Presses the link | What he made from your Plex file, up to 1080p; play and pause shared | No, with a rented server holding the copy; yes, with a port | $4 to $6 a month for the server; nothing with a port | Medium to large (C7 to C9) |
| A room at a link, straight from Plex through him | A browser | Presses the link | Plex's own conversion as the film plays; one quality for all | Yes, while the film plays: a line outward to the rented server, or a port | Your Plex Pass; $4 to $6 a month for the server, or nothing with a port | Medium to large (C16), after C0's trial of it |
| The cinema: a room of our own at a link | A browser, and Discord's sign-in once | Presses the link | The file's own picture where their device plays it, 4K and HDR too; else a 1080p made from it; play and pause shared | Yes, while an evening is open: one forwarded port, your choice | Nothing each month | Large (C17 to C25) |
| The same room inside Discord | Discord, and to be named a tester | Presses his button in a voice channel | As the row above, inside Discord | As the row above | As the row above | Medium to large on top of the cinema (C10 to C15) |

**What I'd do,** now that native quality is the aim. Build the usher with stage 1: it gives your friends a button from the first evening and opens nothing. Run the two trials early, C0 and C17: they cost an afternoon, open nothing, and say whether your films, your line and your friends' browsers can do it. If they can, build the cinema next (C18 to C25), and leave stage 2's built slices (C7 to C9) and the straight road (C16) unbuilt: the cinema shows a better picture than either, to a guest list that is checked. C6's evening by hand is still worth having once, for nothing: it shows whether your friends take to a film at a link in a browser. If C17 says no, stage 2 stands as written. The room inside Discord (stage 4) comes last, if at all, as a frame around the cinema's page.

## What is hard, and what isn't

- **Not hard:** finding a title and posting a card. A dozen documented calls. Noticing that you began sharing your screen, and posting a button.
- **Fiddly, and seen only on a real install:** the quiet install, the claim, and which of two forms the server takes for a new library. C0 is a morning that settles all three.
- **Not ours to fix:** Plex's model is accounts and shares. No amount of building gives Plex a link.
- **Somebody else's:** a watch-party site can change, slow down or refuse a program. He has to fail politely and fall back to the shared screen.
- **Hard:** a copy on the internet that only your guests can fetch, and above all a room of our own.
- **This PC is a laptop.** Films play only while it is on, awake and you are signed in. Fritz's own model sits on the same graphics card.

## Design, stage 1: Plex, with Fritz as finder and usher

### C0. Tried on this PC first (S, with your say: it downloads and installs Plex)

A morning, before any code of his is written. Each answer picks a branch below.

1. **The quiet install.** Fetch today's installer from Plex's address, check it, run it with the three switches. See: does Windows ask once, does the server start by itself, does a browser open, who signed the file.
2. **The claim.** With your token from the PIN sign-in: does `POST /myplex/claim` claim the fresh server from this PC? If not, does opening the server's own claim page (`/myplex/launch`, what its tray opens) do it with the same browser sign-in?
3. **A library by API.** Which form the server takes: `POST /library/sections/all` as Plex's description has it, or `/library/sections` as python-plexapi sends it.
4. **The links.** Does the title's link open the film in a browser at home, for you and for a second account in your Plex Home? What does somebody with no access see? Do `https://watch.plex.tv/` and a film's page there open the Plex app when pressed in Discord on an iPhone and on an Android phone, and on which screen?
5. **A session, seen from outside.** With two accounts in a Watch Together session: does the invited phone get Plex's notification, how soon does the row show, and what does the server's list of playbacks say about the two?
6. **His servers, counted.** He says how many members each has.
7. **Plex's own stream, for two players.** On this PC only, with nothing opened. A script of mine asks Plex for a film as a list of pieces and plays it in two players at once. Does one conversion serve both? Does it last without a player's reports, and with them? What does a jump cost? Which sound track does it take? How fast does Plex convert on the processor alone, which is all it does without a pass, and how does his model answer meanwhile? It decides whether [the straight road](#straight-from-plex-with-no-copy) is worth a slice.

It leaves Plex installed and signed in on your PC, which is where stage 1 wants it anyway.

### What C0 found (28 December 2026)

Tried with Plex Media Server 1.43.6.11212, no Plex Pass, and one film: Blender's *Sintel* (15 minutes, 1080p H.264 at 10 Mbps, 5.1 Dolby Digital, ten subtitles), which is free to use.

1. **The quiet install works.** The three switches do what they say. Windows asks once, and the server answered 12 seconds after the start, that question included.
   - **The file can be checked well.** winget's entry for it carries a SHA-256, where Plex's own listing has only SHA-1. It is signed by *Plex, Inc.* with a certificate that lives a few days, so C3 checks the signer's name and the time stamp, never one certificate.
   - **A browser does open.** Until it is claimed, the server opens its claim page at every start, `-noninteractive` or not. Starting it a second time while it runs opens nothing.
   - **It brings more than a server:** it starts with Windows, adds an update service, and adds four firewall rules that let it in on every kind of network. It listens on the whole home network, not only on this PC. C3 says so before the install.
   - **Remote access and the relay can be off before anybody signs in,** by two values in its registry key, set while it is stopped (`PublishServerOnPlexOnlineKey` and `RelayEnabled`, both 0). They held through the claim. The first is off by itself; the relay is on unless this is done.
2. **The claim wants Plex's own page.** `POST /myplex/claim` answers 401 on a fresh server, with a good claim token and whichever way your token is sent: it wants the token of an admin, and a server without an owner has none. The server's page did it, in under ten seconds in a browser already signed in to Plex. The server opens that page itself, at its start; asked for by a program without an admin's token, it is refused as well. So C3 starts the server and lets it open the page, and Fritz's own sign-in comes after.
3. **A library by API:** `POST /library/sections`, with `location`, as python-plexapi sends it. The published `POST /library/sections/all` answers 404. The film was found, matched and described within a second.
4. **The newer sign-in works** with the packages he has: a key of his own (Ed25519), a token for seven days, renewed without you. Two things to know:
   - **There are two keys.** The account's token is for plex.tv alone, and the server refuses it. The server's own key comes from plex.tv's list of your servers (`/api/v2/resources`), as Plex documents. He seals both.
   - **Asking every two seconds is too often.** Plex answered every second question with 429 after two and a half minutes. Five seconds, and slower after a 429.
5. **The links.** Somebody who isn't signed in sees *Not found* at the title's link: no title, no server's name. The film's page at `watch.plex.tv` opens by the title's short name. Still to try: you and a second account in the browser, and the app from Discord on both kinds of phone.
6. **A session, seen from outside.** The server lists a player only once it has reported where it is. The row has the title, the place, playing or paused, and whether it is at home. It was still there 26 seconds after the last report, so a player that vanished isn't noticed at once. Still to try: a Watch Together session with two accounts.
7. **Plex's own stream carries a room,** at home and without a pass.
   - **One conversion serves both players.** Each piece came back the same for the second, and earlier pieces are kept. It begins only when the list is read.
   - **Speed, on the processor alone:** the film to 1080p at 8 Mbps at 21 to 25 times its own pace, with about half of the processor busy while it runs. It works ahead and rests.
   - **The picture can pass untouched.** Asked to copy it, Plex hands on the file's own H.264 and makes over only the sound, to 5.1 AAC: the whole film in 20 seconds.
   - **A jump** two thirds into the film took 3 seconds, converted or copied. The other player's next piece, from before the jump, still came at once.
   - **His model answers nearly as fast:** 113 words' worth a second alone, 108 beside a conversion at full speed.
   - **It lasts without reports as long as pieces are fetched.** A paused film needs them: with one every ten seconds it was still there after 205 seconds. Without any, Plex ended it after 180, and its addresses answered 404 from then on, so it has to be started anew.
   - **Ending it.** The published call wants a Plex Pass (401 without). The one the hobby projects use ends the conversion without.
   - **Not settled:** which sound track it takes, HEVC and 4K. *Sintel* has one track and neither of the others.
8. **Your servers aren't counted.** His log names them, not their size.

**What it changes**

- **C1** keeps two keys, and asks plex.tv for the server's when the server refuses the one he has.
- **C3** changes its order: install, claim on the page the server opens, then Fritz's sign-in, then your films. The switches for remote access are set in between, and the row says what the install brings.
- **C17** has a third way to try beside its own cuts: Plex passing the picture on untouched. For H.264 films that could spare the cinema an original rung of its own making. What speaks against it is in [Straight from Plex, with no copy](#straight-from-plex-with-no-copy): Plex's converter would serve people without a Plex account.
- **C16's trial passed,** for one H.264 film. Its place is unchanged: in reserve.

### C1. The brain talks to the server (M)

_Built 28 December 2026 in `plex_client.py`, with the keys at rest in `plex_keys.py`. Tried against the server C0 left: it renewed its token with nothing but its own key, asked plex.tv for the server's, then searched, read *Sintel* in full, fetched its poster, had the library looked through again and asked after updates. Making a library, and a sign-in approved from start to end, were tried in C0's trial and only against the stand-in since. Until C3 has its page, he is let in with `python plex_client.py sign-in`._

_What plex.tv says when it won't have him, tried the same day, as its documentation only lists the numbers: 422 to every proof it refuses, with the reason in words. "JWK not found" is a device it doesn't know, which is what one taken off your list should become; "Signature has expired" is this PC's clock running slow; "Invalid nonce" only wants another try. He tells the three apart. Not tried: taking him off the list for real, and signing in a second time as the same device._

- **A small client of his own, `plex_client.py`,** over the documented API alone, as `gw2_client.py` is for Guild Wars 2: identity, search, one title in full, a poster, libraries (list, make, scan), who is playing what, the account's state, updates.
  - Why not python-plexapi: he needs a dozen calls of the two hundred, it blocks, and half of what it adds is the undocumented plex.tv side this plan stays off. It is the reference to read while writing.
  - It names itself as Plex asks (`X-Plex-Product: Mister Fritz`, an identifier made once and kept) and asks for the API version it was written for.
  - It expects 503 while the server starts, a server that isn't running, and a token that was taken back, and says each in plain words.
  - Calls run off the event loop (`bot_adapters.run_blocking`), with short timeouts.
- **Settings:** `PLEX_ENABLED` (off), `PLEX_URL` (`http://127.0.0.1:32400`). Each with its line in `.env.example`, its README row and its place in `bring_over.py`.
- **Two keys, both sealed** with `secret_box`, never in `.env`, and never in a log line or an error: the account's, for plex.tv, renewed within its seven days, and the server's own, asked of plex.tv again when the server refuses it.
- **Tests** run against a stand-in server that answers as Plex's description says. Nothing in CI installs or reaches Plex.

### C2. He finds a film, for the people you named (M)

_Built 28 December 2026: who may ask and what is shown in `plex_guests.py`, the card and the commands in `discord_plex.py`. Tried on the server C0 left, with *Sintel*: found by its name and by its beginning, its card made, its two links, and nothing shown before a library was ticked. His real model was asked nine things over a made-up library: it looked where it should, said what wasn't there, sent people to `/watch`, and had no tool for somebody not on the list. Not tried: a card on Discord itself._

_What was settled in the building:_

- _**Nothing is shown until you tick it.** Until C3 there is no setup that made the libraries, so `/plex libraries` asks which he may show. C3's page can use the same table._
- _**In a private message only you may ask.** The lists are kept by server, and there is no server there._
- _**`/plex stop`** switches a server off and keeps its names, for when it is switched on again._
- _**Not in the web chat, not even you.** A name is typed there and not proven, and Google's and Guild Wars 2's tools stay out of it for the same reason._
- _**The account itself is named,** not whoever it is linked to._
- _**"Plex's page on it"** is what the second button is called. *In the Plex app* waits until somebody has pressed it on a phone._
- _**He finds by title alone.** Plex brings up the films of an actor or a director too, marked as such, and he leaves those out. "What comedies have we got" has no answer yet._
- _**A link typed into `/watch`** got a line at first; with C5 a YouTube video's gets F40._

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
  - a button **In the Plex app**, the film's page at `watch.plex.tv`, if C0 saw it open the app from Discord;
  - a button **Watch together**, which answers only the presser with what there is: the steps for Plex's own, and for you the ways of C5 and C9.
- **What he may show:** the libraries his setup made. A library you add in Plex yourself is his to search only once you tick it (C3).
- The card is seen by everybody in the channel it is posted in, on the list or not. Where he posts is your choice of channel.

### C3. Setup installs it and signs it in (L)

_Built 28 December 2026, in two parts. First rows 3 to 5 and the status row: the brain's half in `plex_desk.py`, the page in `desktop/src/control/sections/Plex.tsx`. It was tried on the server C0 left, with a library made of a trial folder and taken away again. Then rows 1 and 2, which are the app's own (`desktop/src-tauri/src/plex_server.rs`), and `scripts/setup.py --plex`. Of those, reading Plex's listing and checking the installer were tried on the real ones: the file C0 fetched passes, and with one byte changed it doesn't. Not tried: an install or an update begun from the app, what its installer ends with after a no to Windows, the page in the app itself, a sign-in approved from it, and the names asked of Discord._

_What was settled in the building:_

- _**It goes through the link,** as the moon banner of plan 28 does, and not through `setup_steps.py`: so it serves a brain the owner runs themself as well as the one the app runs, and the names come from the brain that is on Discord. The install, which is the PC's own matter, will be the app's._
- _**What his setup makes he may show at once.** A library that was in Plex already waits for its switch, as before._
- _**A folder that is a library already** is that library: it is switched on, and no second one is made._
- _**What Plex couldn't match** is asked of Plex itself: *Unmatched* is one of the filters a library has, and a page of none gives the count alone. Both are in its documentation, and both answered as they should on 1.43.6._
- _**A name is found by its beginning.** That is all Discord lets him ask without the intent to know who is in a server._
- _**One row for the server, and what it offers follows how it stands:** *Install it…* where there is none, *Start it* where it is off, *Open the page again* until it has an owner, *Update Plex…* where Plex has a newer one. Those are there only where the desk, the brain and the server are on one PC._
- _**Whose installer it is, is Windows' word.** Plex's listing has only a SHA-1, which is weak, so the file must also carry a good signature of *Plex, Inc.* The app and the script both hold it from the check until it has run, so that nobody can change it in between._
- _**Remote access and the relay** are switched off only for a server that is new here. One that has had an owner, or where somebody chose, is left as it is._
- _**A server with an owner is never restarted** but to update it. *Open the page again* restarts one only while it belongs to nobody._
- _**Windows' question is waited for without end.** In the first trial of an update, on the evening of the 28th, the PC was locked: the question stayed up unanswered, and the app gave up on it after half an hour, though a yes would still have installed Plex. It now waits as the script does. The question was answered two hours later, and Plex went in. The trial was then run again with its owner at the PC: fetched, checked, allowed, put in and answering in 15 seconds, its owner and its settings as they were. A first install, the claim and a "no" to Windows are still to be seen._

A section **Settings › Plex** in the desktop app, after Google, built as plan 25's was: rows that each do one thing and say what went wrong on the row.

1. **Install Plex Media Server.** Reads Plex's listing, shows the version and its 96 MB, fetches it from Plex with the transport that fetches his voice, checks size, hash and signer, and runs it. Windows asks its question; that is yours to answer. It waits until the server answers on 32400.
   - If the quiet install fails or C0 found it unfit: *Open Plex's download page*, and wait, as with Ollama.
   - A server that is already there is found and used. Nothing is installed twice.
   - It says first what comes with it: a start with Windows, an update service, and firewall rules that let it in on every kind of network.
   - Remote access and the relay are switched off before the server is claimed.
2. **Claim the server.** A fresh server opens Plex's own page by itself, and you sign in there. The row waits until the server says it has an owner. *Open the page again* restarts the server, which is what brings the page back.
3. **Let Fritz in.** Opens Plex's approval page for him, asks every five seconds, and seals both keys (C1). The newer form, with a key of his own.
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

_Built 28 December 2026. Not tried on a real newer version, since Plex had none that day. What was settled in the building:_

- _**The update is the app's, not the server's.** The server has a call that applies one, but C0 saw it refuse without saying why. So *Update Plex…* fetches Plex's installer and runs it over the old one, the same way and with the same checks as the first time. Windows asks once. It asks Plex as you press it whether somebody is watching, and says so._
- _**The card on the desk is his note.** He leaves it once for each version (and again after he was restarted), not over a note of his own less than a day old, and takes it off once the newer one is in._
- _**Who is told what to do.** You hear what puts it right, and anybody else hears that it is yours to put right. A server on another PC is said to be perhaps asleep, one on this PC perhaps not running._
- _**No line in Diagnostics:** Settings › Plex begins with one, and a second would say the same of the same question._

### C5. Film night: the event, the usher, and Plex's own (M)

_Built 28 December 2026: `discord_film_night.py`, with what it keeps in `film_nights.py`, and his tool `propose_film_night`. Tried against stand-ins alone, on Discord's library itself: not yet on Discord, nor with somebody's real screen. What was settled in the building:_

- _**The words of the event are code's.** The model names a title, a day and a place. Which film that is, its name and how long the evening is come from the library: the film's length, half an hour beside it, and up to the next half hour. Where more than one film answers, he asks which._
- _**He looks at the event again before its time.** Discord tells him nothing of a change to one, short of another intent, so he asks each hour and once more when it is due. One that was put off waits for its new time. After an hour's lateness nothing goes up any more._
- _**The ways are under Watch together,** for you alone, beneath the steps for Plex's own: the card itself has no button that only one person may use._
- _**A pause of two minutes is no end.** Whoever shares another window stops for a moment, and nobody is called twice for it._
- _**One film in a server at a time.** Another takes its place, and one that nobody begins is dropped after twelve hours._
- _**It outlasts a restart of his.** What is shown is in `fritz.db`, and he looks again at each login whether you still share your screen._
- _**Whom to call is kept no longer than it is needed.** The names go from `fritz.db` as he calls them, and a `/forget` before that takes one off._
- _**`/plex stop` counts for the evenings to come,** but for one you asked for yourself. The event stays on the calendar: whoever made it can call it off._
- _**A card or a call goes up once,** though Discord's answer to it be lost: he asks again under the same number, which Discord knows it by. That Discord then puts up no second one is by its documentation, and untried._
- _**The card doesn't say who has joined Plex's own.** C0 didn't see the server's list of playbacks show it, as that takes a second account._
- _**F40** takes the plain link, for anybody who can use `/watch`: nothing of yours is in it. Whether it starts Watch Together in the channel you sit in is still to be seen with two people._

- **With the events he already makes.** "Film night on Friday at 8, Alien" becomes a server event with the poster as its picture, and at eight he posts the card where it was asked.
- **The usher, for friends who have only Discord.**
  - On the card, for you alone: **I'll show it**. He asks in which voice channel, offering the one you are in.
  - The card then says where, with a button **Join** that holds that channel's address.
  - The moment you start sharing your screen there, he posts once that it has begun, with the same button, and pings the people you named who aren't in the channel yet. When you stop, the card says it is over.
  - He never joins the channel for this, and plays nothing.
  - Settings › Plex gets a short page on showing a film well: share the player's window so only its sound goes out, what a black picture means, HDR off for the evening, what Nitro or a boosted server adds.
- **Plex's own Watch Together, for people who have Plex.**
  - You start it in Plex and pick who. Then, on the card: **Call them**. He pings those you choose, with two buttons, *Plex on a phone* and *Plex on a computer*, and the words: Home, the Watch Together row, Join.
  - If C0 saw the server's list of playbacks show it, the card says who has joined.
- **None of this opens this PC** to anybody, and none of it needs a pass at home.

## Design, stage 2: a room at a link

A link in a private thread. The people you named press it and watch in a browser, with no account, while talking in the voice channel.

### C6. Tried by hand first (S, nothing built and nothing opened)

An evening's worth of answers, with one real film and two friends, one of them on a phone.

1. **Your line.** Its upload speed, measured. Whether your provider shares your address, which Plex's own status says after C0.
2. **A room where your browser sends the film.** At WatchParty, by hand: a room, *File*, one of your own MKV files. Does it play, with *Convert* if it must? Which sound track and which subtitles get through? How does 5 Mbps look? Can a friend pause? How far behind is the picture? How does the link open from Discord on a phone?
3. **The same film as a shared screen,** at your Discord tier, for the comparison.
4. **Whether its room-making call answers a program** that isn't its own bot: one polite call. If not: its own bot in your server, the site's maker asked, or the site run on a machine of ours.
5. **What your films are made of.** Plex's page for a title shows its format under *Get Info*. Three or four of the films you would show, noted down, say how much converting a fetched copy would take.

What it decides:

- **Your browser's picture is good enough:** C9 with *File*. C7 and C8 aren't built. Past about five viewers it wants WatchParty Plus, $5 a month.
- **It isn't, or shared pausing matters:** C7 and C8, then C9 with an address. The rest of this stage is that road, written out.
- **Neither is worth it over a shared screen:** stage 2 ends here, with the usher doing the job.
- **You would rather have no copy and no wait:** the straight road, if C0's trial of it passed. It is written out under [Straight from Plex, with no copy](#straight-from-plex-with-no-copy).

### An evening with a fetched copy

Written out on 28 December 2026, at the owner's asking, with the film coming from the Plex server.

1. Somebody you named asks him for a film, or you do, with `/watch` as in stage 1. He finds it in your Plex library and posts its card.
2. On the card, for you alone: **Make it ready.** He has already asked Plex what the film is made of, so the button says what it will take: *ready as it is*, *a few minutes*, or *about twenty minutes*. You pick the sound track and the subtitles, once.
3. He makes the copy from the file Plex names, and sends it to the place it will be fetched from. The card shows how far both are.
4. **A room at a link.** He makes the room with the film loaded and paused, opens a private thread with the people you named, and posts the link there as a button.
5. Each friend presses it. A browser tab opens, on a phone too, with no account and nothing to install. They stay in the voice channel to talk.
6. You press play, and everybody is in step. Pause and seek are shared, or yours alone if you lock the room.
7. Each friend's browser takes the sharper or the lighter picture, as their line allows, and may switch the subtitles on.
8. **End the evening.** The copy goes from where it was fetched and from this PC, its address stops answering, and the thread is closed.

### What a fetched copy gives, and what it doesn't

- **The film itself, not a picture of your screen.** Up to 1080p whatever your Discord tier, and made once however many watch.
- **Your line stops mattering during the film,** with the door I'd take. The copy is sent once beforehand, so this laptop can be asleep while ten people watch.
- **Friends need a browser,** and a phone's will do.
- **A wait beforehand,** from a minute to about an hour by the film and your line, said before you press.
- **One sound track and one set of subtitles** for the room, picked beforehand. **(its source)**
- **No guest list.** The link works for whoever holds it. So does the film's address, which the room shows to everybody in it. Both die with the evening. Only a room of our own checks who is asking (stages 3 and 4).
- **A copy of the film rests outside your home for the evening.** The host's terms on what may be put there apply.
- **Somebody else's site** stands between you and your friends, and one person runs it.

### From a title in Plex to the file

All of it by Plex's published API, with the token he holds from stage 1.

- **What he asks.** One call for the title in full. Plex answers with its versions, each version's files, and what is in each file: the picture's format and bit depth, its size and bit rate, every sound track with its language, and every subtitle with its kind. **(Plex)**
- **Where the file is.** Plex gives the file's path on the server's own disk. **(Plex)** Plex is on this PC after C0, so he opens that file where it lies, to read and nothing else. He opens it only if it lies inside one of the library's own folders, as Plex lists them. He never writes into those folders.
- **Plex on another machine in the house,** a NAS say: you tell him once what that machine's folder is called from this PC. Failing that, Plex hands a file over by a documented call, marked as a download so that people who are watching come first. **(Plex;** whether that call wants a Plex Pass: **untried)** A Plex server outside your home isn't planned for.
- **Somebody else's server that is shared with you** isn't used. Only one you own.
- **Which version.** A title can have several: a 4K one and a smaller one, or one you had Plex optimise. He takes the one that needs least work. Whether an optimised one shows as a version of the title: **(untried)**.
- **Episodes** are titles like films. Several can be made ready, and a room takes a list of up to 25 in order. **(its source)**
- **What the copy leaves alone: Plex's own converter.** It is made for Plex's players, and it works as a film plays, not beforehand. Plex stays the catalogue, and the copy is made from your file. Using Plex's converter instead is [the straight road](#straight-from-plex-with-no-copy).

### How much converting a film needs

Known from Plex's answer before anything starts. Every browser plays H.264 picture at 8 bits with stereo AAC sound, and little else plays everywhere. **(reported)**

| What Plex says the file is | What he does | For two hours of film |
|---|---|---|
| An MP4 with H.264 at 8 bits and stereo AAC, at or under about 6 Mbps | Nothing, or a rewrapping. The file is the copy. | Seconds |
| H.264 at 8 bits in an MKV, or with AC-3, DTS or 5.1 sound, at or under about 8 Mbps | The picture is copied untouched, the sound is made stereo AAC, and the film is cut into pieces. One quality. | A few minutes |
| HEVC, 10 bits, 4K, HDR, or a high bit rate | The picture is made anew, at 1080p and at 720p. | About ten minutes for each quality on this card **(reported**, from NVIDIA's figures; **untried** here**)** |

- You can always ask for the full conversion, to have both qualities.
- **HDR** has to be turned into ordinary colours or it looks washed out. It is the slowest case, and Dolby Vision can come out with wrong colours. **(untried)** He says so on the card first, and takes a plain version if the title has one.
- **Sound.** The track you pick, made stereo. Offered first: the one Plex marks as chosen. **(Plex)**
- **Subtitles.** Text subtitles inside the file are turned into the kind browsers show. Those that lie beside the file, or that Plex fetched for you, Plex hands over by a call of its own, which can also change their format. **(Plex)** Subtitles that are pictures, as on discs, have to be drawn into the film, and that means the full conversion.
- **Beside his model.** The conversion uses the graphics card his model sits on. It runs only when you press, never during the film, and not on battery. How much slower he answers meanwhile: **(untried)**. If the card is busy or refuses, the processor does the work, several times slower.

### The copy

- **Pieces.** A list, and about 1,200 small files for each quality, six seconds of film in each. A browser fetches them as it plays, and picks the quality its line can carry.
- **Two qualities:** 1080p at about 5 Mbps and 720p at about 2.5, with the same stereo sound. About 7 GB for two hours.
- **Where it is made:** a folder of his own, never in your library. Capped at 20 GB unless you change it. A copy goes when its evening ends, or after three days unused. Anything a crash left behind goes at his next start.
- **Nothing in its names says which film it is.** The folder and the address are random.
- **The converter** is ffmpeg, fetched like Plex's installer: a row in Settings › Plex fetches a build from its maker at your click, checks it, and keeps it in a folder of his own. Never carried in Fritz's installer.

### Where it is fetched from: the door I'd take

**A small rented server that holds the evening's copy.** $4 to $6 a month. **(reported**, from the hosts' pages**)**

- **He sends the copy to it once, before the film.** After that your friends fetch from there. This PC serves nothing, nothing reaches into it, and nobody is shown your home address.
- **Your line sets the wait, not the picture.** Both qualities are about 7 GB: about 45 minutes at 20 Mbps of upload, under 25 at 40. The lighter quality alone takes a third of that.
- **The laptop can sleep** once the copy is there.
- **Starting early.** The pieces go in order, so the film could begin once its first minutes have arrived, if your line sends faster than the film plays. Skipping ahead would then have to wait. Off until tried. **(untried)**
- **What is on it:** a web server of the ordinary kind that gets and renews its own certificate, as Caddy does **(Caddy)**, and one folder. Nothing of Fritz's runs there.
- **How he sends:** with the file-sending tools Windows carries (they are on this PC), and a key made for this that can do one thing there: put files into that folder and take them out. No password, and no command line on the server.
- **Setting it up.** Renting it is yours: an account and a card at the host. He shows one block of text to paste into the host's first-start box. It sets up the web server, the folder, that key, and the system's own security updates. Then Settings checks the door: can he put a file, can the world fetch it, and is a look into the folder refused.
- **A name.** Browsers fetch the film only over HTTPS, and a certificate that browsers trust needs a name **(Caddy)**: a domain of yours, about $10 a year **(not priced here)**, or a free one from a naming service.
- **Room for it.** One film in two qualities wants about 10 GB free. What the cheapest sizes offer: **(not read)**.
- **Traffic.** Ten people at the sharper quality take about 45 GB an evening. The smallest allowance is 500 GB a month. **(reported)**
- **If it were broken into:** it holds one evening's copy, and no way back to this PC.

**The other doors,** if you would rather:

- **An upload to storage,** such as Cloudflare's R2. The same shape, nothing a month for one film, a domain of yours with Cloudflare, and its terms on rights. **(Cloudflare)**
- **A forwarded port.** Free, and served from this PC. It shows your home address, your line carries every viewer at once (about 33 Mbps for ten at 720p, 67 at 1080p), the laptop has to stay awake, and it can't work behind a provider's shared address.

**Whichever it is:**

- An address is long and random, made for one evening, and dead when it ends.
- It serves that one copy. Nothing else is reachable through it: not the panel, not the web chat, not the desk's socket.
- The room's player needs the server to say which page may fetch the pieces. **(hls.js)** He names the room's site and no other. That keeps other pages from borrowing the film. It doesn't stop a program fetching it directly.
- A cap on how many devices fetch at once, a few more than the people you named, and on how much.
- He keeps counts for the evening: how many devices, and how much was fetched. A stranger's fetching shows as one device too many.
- **Said plainly:** whoever holds the address can fetch the film while it lives, and the room's site sees it. A room at a link is guarded by where the link is posted, not by who presses it.

### The room at the site

At WatchParty first.

- **Made by one call,** with the film's address, or a list of up to 25 for episodes. The room opens with the film loaded and paused. **(its source;** from a program that isn't its own bot: **untried**, C6 asks**)**
- **If that call says no:** you make the room in your browser and give him its link, and he gives you the film's address to paste in. Two steps more for you.
- **What the address has to be:** HTTPS, with `.m3u8` in it for a film in pieces, or a plain file. **(its source)**
- **On phones.** Where a phone's browser can't run the room's player, the page hands the address to the phone's own. **(its source)** iPhones play films in pieces by themselves. **(reported)**
- **Controls.** Anybody in the room may pause and seek. To keep that to yourself you sign in at the site and lock the room. A room's owner can also put a password on it. **(its source;** whether a free account may: **untried)** That account is yours to make.
- **Subtitles.** The room holds one subtitle file for everybody, by address or by upload, and each person switches it on for themself. **(its source)** It is set inside the room, not by the call that makes it. So he gives you the subtitle's address to paste under *Subtitles*, once.
- **The link** goes into a private thread with the people you named, as a button. He needs Discord's leave to make private threads in that server. Being added to one tells each person.
- **A second site** behind the same shape: Watch2Gether, by its documented call. It takes a film in pieces, shows advertising, and has no subtitles. **(its own; its staff's posts)**
- **When the site says no,** he says so in a line and offers the shared screen.

### If the link proves too loose

A room at somebody else's site can't know who your friends are. A guest list at a link takes a room of our own, at an address of its own, with Discord's sign-in at the door. Discord tells an application who somebody is, once they agree to it. **(Discord)** That is stage 3: [the cinema](#design-stage-3-the-cinema-an-app-of-its-own-at-a-link).

### C7. A copy for the evening (L)

- Reading a title's make-up from Plex, choosing the version, and naming the work with its estimate. Tried against saved answers of Plex's for a dozen kinds of file.
- The converter's row in Settings › Plex.
- **Make it ready** on the card, for you alone: the sound track and subtitles to pick, how far it is, how long it took, and a way to stop it.
- The three kinds of work, the pieces in two qualities, the subtitles alongside.
- The folder, its cap, and the clearing up.
- Tried in tests with a stand-in for the converter. Then once for real on this PC, with three films of different make-up: the time each took, the card's memory beside his model, and each copy played in three browsers and on a phone.

### C8. Where the copy is fetched from (M to L, with your say: this is the door)

- By C6's numbers and your word: the rented server, unless you choose another door.
- The text to paste at the host. Settings › Plex gains *The door*: its state, the check, the room left on it, and the traffic used this month.
- Sending in order, with its progress, and picking up where it stopped after a break in the line.
- Addresses, caps and counts as above. Removal when the evening ends, and a check that the address then answers nothing.
- What was sent, when it was removed and how many devices fetched goes in the audit log. No title, and nobody's address.
- Tried in tests against a stand-in server. Then for real: a test clip sent, fetched from a phone on mobile data, and gone afterwards.

### C9. The room and its link (M)

- **On the card, for you alone: A room at a link.**
  - With *File*: he tells you alone the three steps in the room, and waits.
  - With a copy: the room opens with the film loaded.
- The private thread, the button, and the subtitle's address for you.
- **Sites behind one shape:** WatchParty first, Watch2Gether second, others if wanted. Which one is a setting.
- **End the evening,** by your button, or by itself six hours after the room was made: the copy, its address and the thread.
- **Before the first real evening:** the whole of stage 2 read by somebody who didn't write it. Then one film night with the ten, and what it taught.

### What would stop the fetched copy

- C6 shows that your browser sending the film is good enough.
- Most of what you would show is 4K with HDR, and the converted picture disappoints.
- No rented server is wanted, and your line is too thin for a forwarded port.
- The room's site refuses a program, and making each room by hand is too much bother.
- You would rather not wait before a film: the straight road below, if its trial passes.

### What the fetched copy comes to

- **To build:** medium to large, in three slices. All of it is ordinary work: reading Plex, running a converter, sending files, one call to a site.
- **Each month:** $4 to $6 for the server, and a name for it.
- **Each evening:** from a minute to about an hour beforehand, most of it sending. Nothing during the film.
- **Kept for later:** the cinema makes its 1080p and 720p the way this copy is made (C19), and the rented server is the door it could fall back on.

### Straight from Plex, with no copy

Written on 28 December 2026, when the owner asked whether a room could play straight from the Plex server.

**It can, in three ways.** One is already stage 1, one I would refuse, and one is new here.

1. **In Plex's own apps.** Everybody plays from your server itself, and Plex converts for each device as it needs. That is stage 1 with Plex's own Watch Together (C5). It asks of each friend a Plex account, your friendship and a share of the library, and of you a Plex Pass for those away from home. It is the only way in which nothing stands between a friend and Plex.
2. **Plex's own address, pasted into the room.** By what is written it would play. **(Plex; python-plexapi)** I would not do it:
   - The address carries a key, and the only temporary key Plex makes opens the whole server for up to 48 hours. **(Plex)** The room shows the address to everybody in it, and the room's site sees it.
   - It names your home's address. **(Filippo Valsorda, 2015)**
   - Each browser that opened it would ask Plex to start over. **(Playdarr's source)**
   - Nobody would report to Plex as a player must, so Plex may end the conversion. **(Plex; untried)**
3. **Through him.** The room is handed an address of his, and behind it he asks Plex. This is the new road, and the rest of this part is about it.

**How it goes**

- **The key stays here.** The room's address is his: long, random, for one evening. He asks Plex on this PC with the token he holds, and nothing he passes on carries it.
- **One conversion for the room.** He starts Plex's converter once and hands everybody the same pieces, so ten cost what one does. **(Playdarr's source;** two players on this PC: **tried in C0)**
- **He keeps it alive** by reporting to Plex as a player does, which a pause of more than three minutes needs, and ends it by Plex's published call when the evening ends. **(tried in C0;** the published call wants the pass**)**
- **One quality for everybody,** chosen before play: 1080p at about 5 Mbps, or 720p at about 2.5 where a friend's line is thin. **(Playdarr's source;** whether Plex gives two from one conversion: **untried)**
- **Sound and subtitles** are picked once for the room, as with a copy. Text subtitles go alongside as a file. Plex draws picture subtitles into the film by itself. **(Plex)** Picking a sound track may mark it as chosen in your own Plex too. **(untried)**
- **A jump in the film** starts the conversion afresh from the new place: a few seconds' wait for everybody. **(Playdarr's source)**
- **The room, its link, the private thread and *End the evening*** are C9's, unchanged. The card gains *Play it straight* beside *Make it ready*.

**What it gives**

- No copy, no wait beforehand, and no converter to fetch. Any film in the library, on the spot.
- Nothing rests outside your home. Pieces pass through, and are gone within minutes if the rented server keeps them at all.
- Plex does the converting, drawn-in subtitles included.

**What it costs**

- **This PC serves while the film plays.** The laptop stays awake, Plex converts beside his model for the whole film, and a door stands open for those hours.
- **The door.** One of two:
  - *The rented server in front.* Its web server takes your friends' requests and passes them to this PC through a line this PC opens outward, as the cinema does. Your home address stays hidden. If it keeps each piece for a short while, your line sends each piece once however many watch. **(my reckoning; untried)** Nothing is left on it afterwards.
  - *A forwarded port,* with a name and a certificate on this PC. Free. It shows your home address, your line carries every viewer at once (about 33 Mbps for ten at 720p, 67 at 1080p), and it can't work behind a provider's shared address.
- **Your Plex Pass.** Without one Plex converts on the processor alone. **(Plex)** And Plex charges for watching from outside the home, while a go-between on this PC looks to Plex like a player at home. With your pass that charge is paid. Without it I would not build this road.
- **It leans on how Plex's converter behaves** for a player that isn't Plex's. Part of that is written down, and the rest is learnt from other people's source.
- **It is the furthest from how Plex means its sharing.** Its converter would serve people who have no Plex account. Plex's terms are silent on links and on bots. **(Plex's terms;** the reading is mine**)**

**Beside the copy**

| | A copy, fetched (C7 to C9) | Straight from Plex (C16) |
|---|---|---|
| Before the film | A minute to about an hour | Nothing |
| During the film | This PC may sleep | This PC serves, awake and converting |
| Your line | Sets the wait only | Carries the film as it plays |
| Picture | Two qualities; each browser picks | One quality for all |
| A jump in the film | At once | A few seconds for everybody |
| Outside your home | A copy rests there for the evening | Nothing rests there |
| Fetched and installed | ffmpeg | Nothing more |
| A Plex Pass | Not needed | Needed |
| What it leans on | Documented parts throughout | Plex's converter, for a player not its own |
| Each month | $4 to $6, unless a port | The same, and the pass at $6.99 |

**What I'd do.** Keep the copy as the first road for the ten, because an evening then hangs on nothing that can stall while people watch. In C0 one conversion served two players steadily, so the straight road could be built after C9, as the road for an evening decided on the spot. Since the cinema was written out (stage 3), I'd build neither this road nor the copy if its trial passes: it starts as soon, shows the file's own picture, and asks nothing of Plex's converter. C16 stays in reserve, for the case that the cinema isn't built.

### C16. Straight from Plex (M to L, only if C0's trial of it passes and you want it)

- **The go-between,** a program of its own beside the brain, as the cinema is: starting Plex's converter once for a room, passing on the list and the pieces under addresses of his own with the key taken out, reporting to Plex, and ending the conversion.
- **Nothing but a film's pieces** passes through it: not the library, not the settings, not another title.
- **The door,** as above, with C8's caps and counts: an address for one evening, a cap on how many devices and how much, and what was served in the audit log, with no title and nobody's address.
- ***Play it straight* on the card,** for you alone: the quality, the sound track and the subtitles. It says first what the evening will ask of this PC and of your line.
- **Settings › Plex** says whether this road is open: a pass, a door, and what the trial found.
- **While it plays** he may be slower to answer. He says so once in the thread, and *keep awake* is on.
- Tried in tests against saved answers of Plex's. Then for real: a film played to three browsers and to a phone on mobile data, with a jump and a pause of ten minutes.
- **Before the first real evening:** read by somebody who didn't write it, as C9 asks.

## Design, stage 3: the cinema, an app of its own at a link

Written on 28 December 2026. The owner asked whether a separate app that Fritz talks to, serving a link straight to the members of a server, would be worth building, and said what the biggest win would be: people watching at the film's native quality, and not at what Discord can show. I think it is worth building, and that it should be the plan's main road after stage 1. "The cinema" is a working name.

### What native quality means here

- **Discord shows a picture of your screen,** made anew as it goes: 720p at 30 frames for everybody, and more only with Nitro or boosts ([Sharing your screen](#sharing-your-screen)).
- **The cinema sends the film itself.** On its first rung the picture is the one in your file, bit for bit. He cuts the file into pieces a browser can fetch and re-makes nothing of the picture: a 4K film stays 4K, HDR stays HDR, and a disc's picture stays as wide as it is. **(ffmpeg; hls.js)**
- **What a browser can and can't take:**

| In your file | In a friend's browser | What the cinema does |
|---|---|---|
| H.264 picture | Plays everywhere **(reported)** | Sent untouched |
| HEVC picture, 10-bit and HDR too | Safari and iPhones; Chrome, Edge and Firefox on devices whose hardware decodes it **(caniuse)**. Edge also wants an extension from Microsoft's Store (C17) | Sent untouched to those. The rest get the 1080p made from it |
| An MKV file | No browser opens one | Repackaged. Nothing in it is changed |
| Dolby or DTS sound | No browser on a computer plays it **(caniuse)** | Made anew as AAC, keeping 5.1 |
| Sound stored without loss | As above | As above. Kept without loss it plays, but fills the browser's room for sound in seconds (C17) |
| HDR | Shown as HDR on a screen that has it. On another screen the browser turns the colours down itself: right, if a little dark, in Chrome (C17) | Sent untouched. A friend it looks wrong for takes the 1080p |
| Dolby Vision | Some devices **(hls.js;** untried**)** | Sent as it is if the film also carries plain HDR. Else the made rung |
| Text subtitles | Shown by the page | Each friend's own choice |
| Picture subtitles, as on discs | No browser draws them | Drawn into the made rungs. On the untouched rung: not at first |
| Older pictures: MPEG-2, VC-1, AVI files | Don't play | Made anew at the file's own size and a high bit rate |

- **So in a browser the picture can be native, and the sound not quite.** A friend who wants a disc's own sound through a receiver needs one of Plex's apps on a television and a share from you. That is stage 1's way, and it can run beside the cinema on the same evening.
- **Everybody stays in step whatever they are given,** because every rung is cut from the same film.

### The rungs

- **Original.** The file's own picture, with AAC sound that keeps its channels. As wide as the film is.
- **1080p,** made anew at about 8 Mbps with stereo sound, HDR turned into ordinary colours. Every browser plays it.
- **720p,** at about 3 Mbps, for a thin line or a phone on mobile data.
- **Which one a friend gets.** The page asks the browser what it can play, and measures the line with the first pieces. **(hls.js;** untried here**)** A friend can switch by hand, and the film stays where it is.
- **Sound tracks and subtitles** are each friend's own choice, where the film has several. **(hls.js)**
- **Known before the evening.** Plex's answer names the picture, the sound and the subtitles, as in [From a title in Plex to the file](#from-a-title-in-plex-to-the-file). So the card says *original, 1080p and 720p*, or *1080p and 720p only*, and why.

### What your line has to carry

Discord's limit is gone, and this one takes its place. The sums add a quarter to the film's width, for what else the line carries.

| The film | Its width | Two hours of it | Ten watching the original, straight from this PC | The same with the rented server in front | Your 460 Mbps, straight from this PC |
|---|---|---|---|---|---|
| 1080p, as a streaming service stores it | 5 to 10 Mbps | 4.5 to 9 GB | 63 to 125 Mbps of upload | 6 to 13 Mbps | All ten |
| A Blu-ray's own picture | 20 to 40 Mbps | 18 to 36 GB | 250 to 500 Mbps | 25 to 50 Mbps | All ten, up to a width of about 36 Mbps. Nine at a disc's widest |
| 4K, as a streaming service stores it | 15 to 25 Mbps | 14 to 23 GB | 190 to 310 Mbps | 19 to 31 Mbps | All ten |
| A 4K Blu-ray's own picture | 50 to 100 Mbps and more | 45 to 90 GB | 625 to 1,250 Mbps | 63 to 125 Mbps | Seven at 50 Mbps, four at 80, three at 100. The others see the 1080p |

The discs' limits are Wikipedia's, and the services' figures Netflix's. The widths between are my reckoning. Your own films' widths come from Plex, and C17 lists them.

- **Each friend's line** has to carry the rung as well: about 38 Mbps of download for a 30 Mbps film. Where it can't, they get the 1080p, and nobody waits for them.
- **Your line sends 460 Mbps,** by your word on 28 December. With a quarter kept back, 368 Mbps are there for the film.
  - *It carries everybody,* for every kind of film but one. The forwarded port you chose will do.
  - *A 4K disc's own picture* is the one it doesn't carry for ten. Through the port, three to seven see the original and the others the 1080p. A rented server in front, the door you didn't take, keeps each piece as it passes, so that your line sends each piece once and all ten see the original. **(nginx;** untried**)**
  - *Sending a film ahead* to a rented server, as a thin line would have needed, isn't needed.
- **What the figure doesn't say.** It is one measurement, most likely to a server nearby. What the laptop itself sends over the connection it will use for a film, wireless or by cable, and for two hours and not half a minute, is C17's to find.

### An evening at the cinema

1. Somebody asks for a film with `/watch`, and he posts its card, as in stage 1.
2. On the card, for you alone: **Open the cinema.** It says what the film will offer and what the evening asks of your line. Pressed earlier in the day as **Make it ready**, every rung is complete before anybody comes.
3. He tells the cinema the film and who may come. It gives him a link, and he posts it as a button in a private thread with the people you named.
4. A friend presses it, and a browser tab opens, on a phone too. The first time, Discord asks them one thing: may this page know who you are. Their password goes nowhere but Discord, and the cinema is told who they are and nothing else. **(Discord)**
5. On the list, they see the poster and **Join the film.** Not on it, a line that says it is by invitation.
6. You press play, and everybody is in step. You hold play, pause and seek, unless you let the guests.
7. Each friend sees the best picture their device and line can take, with their own sound track, subtitles and volume.
8. **End the evening,** by your button, or by itself six hours after the room was made, or half an hour after everybody has left the film (C25): the room, its addresses and the cut pieces are gone, and the thread is closed.

Started on the spot, the original should be playable within a minute or two, and the made rungs follow while the first minutes play. **(untried)**

The talk stays in Discord's voice channel, and the film's sound comes from the tab. With loudspeakers and an open microphone the film is heard twice, so: headphones, or push to talk.

### The cinema's parts

**A program of its own.**

- A package of its own in the repository, run by the same Python that runs the brain, on web packages the brain already has. Two programs are fetched for it, each from its makers at your click: ffmpeg, and Caddy for the door.
- It imports nothing of the brain's, and a test says so.
- The desk app starts it as it starts the brain: hidden, and ended when the desk lets go of it. Only while the cinema is switched on in Settings.
- **It holds none of his keys.** Not Fritz's Discord token, not Plex's, not his memory or the Google sign-in, and no secret of Discord's. The certificate for its name is kept by the web server in front of it. Broken into, it gives up that evening's film and the list of who may watch it.
- A film keeps playing while the brain is restarted or his model stalls.

**Its talk with Fritz.**

- A listener of its own that never leaves this PC. The desk app makes a random word at start and hands it to both programs, so it is written nowhere.
- **What Fritz can say:** cut these rungs from this file; open a room for this film, these people and these hosts, until this hour; how is it going; end it.
- **What the cinema answers:** a link, how far the cutting is, who is in, how much was served.
- **Fritz does the rest.** He finds the film (C1, C2), reads from Plex what it is made of and where its file lies, checks that the file is inside one of Plex's library folders, and posts the link. The cinema never talks to Plex, to the model, or to Discord as his bot.

**The film's rungs.** Cut by ffmpeg, which is fetched at your click as in C7.

- The original: the picture copied untouched into pieces of about six seconds, cut where the film's own key pictures fall. No graphics card is needed for it.
- The made rungs, on the graphics card, at your word: beforehand where there is time, else while the film's first minutes play. About ten minutes for each from a 1080p film, and longer from 4K. **(reported;** untried here**)**
- Sound tracks and text subtitles as small files of their own.
- **Disk.** The original rung is a second copy of the film for the evening: a 60 GB film wants 60 GB free, and a little more for the made rungs. He says how much before he starts, and doesn't start without it.
- In a folder of its own with random names, never in your library. Gone when the evening ends, or after three days unused.

**Who is at the door.**

- **Discord says who somebody is.** The page sends a friend to Discord, Discord sends them back with a code, and the code is exchanged for who they are. Discord allows that exchange with no secret, given a proof the cinema made for that one sign-in. **(Discord)**
- **Fritz makes that exchange** and tells the cinema who it is (C17): the cinema has no way out to the internet.
- It asks for the smallest thing Discord offers: who they are, and no e-mail. It uses the answer once and keeps nothing of Discord's.
- **Whose application asks:** Fritz's own, so the question a friend sees comes from him. You add one address to it in Discord's Developer Portal. The cinema needs only the application's public number.
- **The list** is the one he keeps for that server (C2), handed over when the room is made.
- **A pass for the evening,** bound to that room, in a cookie the page's own scripts can't read.
- **Every request for a piece is checked** against that pass.
- **A link passed on is worth nothing** to somebody you didn't name. It leads to Discord's question, and Discord's answer is then somebody who isn't on the list. The list is by Discord's own number for a person, not by a name anybody can take.
- **If Discord's sign-in proves awkward on a phone (C17): a link made for one person.** The button in the thread is then one of his own. Pressed, Discord tells him who pressed, as with every button of his, and he answers that one person, where nobody else sees it, with a link that works once, for the first browser that opens it. A link given away before it is used lets in whoever got it, in that friend's seat. It would reword decision 101, so it waits for the trial and for your word. **(untried)**

**The door.** A forwarded port, by your choice on 28 December.

- **One port on your router,** 443, sent on to this PC. The forwarding is yours to do, once, and he shows the steps. Windows' firewall wants one rule for it, which asks you once. **(Caddy)**
- **A web server on this PC stands in front of the cinema:** Caddy, fetched from its makers at your click, as ffmpeg is. It holds the name, and fetches the certificate by itself through that one port. **(Caddy)** The cinema itself listens only inside this PC.
- **Open only for an evening.** Caddy is started when a room is made and stopped when the evening ends. Between evenings the port leads to nothing.
- **A name for your home's address.** A friend's browser wants a name with a certificate, not a bare address. It can be a name your router keeps current by itself, a free dynamic name, or a name of your own. Where your home's address changes, something has to point the name at the new one: the router where it can, else a small updater on this PC with a token that can do that and nothing else.
- **It answers only to that evening's link.** The link he posts carries a long random word. Caddy is given the word in its settings for the evening, and closes the connection on whatever comes without it: no page, no sign-in, no error. **(Caddy)** The one address Discord sends people back to is fixed **(Discord)**, so there the word travels in the value Discord hands back, and is checked the same way. **(untried)**
- **It answers to one name.** Caddy holds a certificate for that name alone. Asked by the bare address, or under another name, it has none to show. **(tried on this PC in C21; from outside it waits for you)**
- **What your friends and the world can see.** Your friends' devices learn your home's address, as with a share in Plex. The name is public once it has a certificate **(Caddy)**, so a stranger can find the door and knock while an evening is open. A knock without the word gets a closed connection. With the word, from a link somebody passed on, it gets Discord's question, and then a refusal.
- **Your line carries every viewer,** which at 460 Mbps it can for all but a 4K disc's own picture. There, three to seven see the original and the others the 1080p.
- **It needs your provider** to give your home an address of its own on the internet, and to let port 443 in. Not every provider does. **(untried)** C17 looks at the first, and C21's first check is the second.
- **What answers the internet:** the page, the sign-in, the clock and the pieces of that evening's film. No folder, no other film, and no part of Fritz.
- **Limits** on rooms, on devices for each person, on how much each may fetch, and on tries at the door.

**The door not taken: a rented server in front.** Written, and not built.

- A web server there holds the name and the certificate, asks the cinema about each request, and keeps the pieces it has passed on. It reaches the cinema through a line this PC opens outward, with a key that can do one thing: listen on one port there. **(Caddy; nginx; OpenBSD's manual)** Nothing of Fritz's runs there.
- **What it would buy,** for $4 to $12 a month: your home address is shown to nobody, no port is opened on your router, and all ten see a 4K disc's own picture, because your line then sends each piece once. **(nginx;** untried**)**
- Because everybody is in step, it needs to keep only the last minutes of the film, so a small disk does.
- Its traffic is the film's size for each viewer: ten watching a 30 GB film is 300 GB in an evening. DigitalOcean's $6 server allows 1,000 GB a month and its $12 one 2,000 GB. Hetzner includes far more. **(their pages)**
- Whether a small rented server sends 300 Mbps and more for two hours, as ten at a Blu-ray's width would ask of it: **(untried)**
- It is the way on if your provider gives your home no address of its own, or if a 4K disc's own picture for all ten comes to matter. The cinema is built so that the door can be changed and nothing else.

**The clock.**

- The cinema's clock is the truth: where the film is, whether it runs, and since when. Each page works out how far its own clock is off.
- A little out, a page plays a few percent faster or slower until it is right. Far out, it jumps.
- Somebody who joins late starts where the others are. Somebody whose line stalls catches up, and nobody is stopped for them, unless you switch on *wait for everyone*.

**The page.**

- One small page in his look: the film, who is here, the rung, sound track, subtitles and volume.
- It carries its player, hls.js under the Apache licence, built in ahead of time. It fetches nothing from anybody else's site while it plays. An iPhone needs iOS 17.1 for it.
- Every refusal in plain words: not on the list, no film on tonight, the evening is over.

**What is kept.**

- At the evening's end the cinema tells Fritz how many came and how much was served. That goes into the audit log, with no title.
- A friend's internet address is seen by the door, as by any site they visit. It isn't kept.

### Who and what the door lets in

You asked on 28 December whether these links can be kept to specific Discord users, so that nobody else can get into your network. From the outside in:

**Who gets the film: the people you named, and nobody else.**

- The list is by Discord's own number for each person, which nobody else can take on.
- Discord says who is pressing, not the cinema and not the link. A link passed on leads to Discord's question, and the answer is then somebody who isn't on the list.
- Taken off the list in the middle of a film, somebody is refused their next piece.

**Who gets any answer at all: whoever holds that evening's link.**

- The link carries a long random word, and without it the door closes the connection and says nothing: no page, no sign-in, no error. **(Caddy)**
- The link is posted in the private thread and nowhere else, and it dies with the evening.
- Between evenings nothing listens on the port.

**What a knock can touch: one program, on one port, on this PC.**

- A forwarded port leads to one port on one PC. It leads to no other device in your home.
- Every knock is read by Caddy first, a stranger's too: it has to read a request to find that the word is missing. A forwarded port can't take that away. So Caddy is kept current: he says when its makers have a newer one, and fetches it at your click.
- The cinema is reached only by a request that carries the word.
- **Boxed in.** Caddy and the cinema run with fewer rights than you have: that evening's folder, their own settings, and nothing else of yours. A flaw in either should then give up that evening's film, and not this PC or what it can reach at home. C17 tried it: the cinema can be shut in with no way to your files, your other programs, your home's network or the internet. Caddy needs the network, so its box is looser: your files and programs shut, the network open. _(C21 did better: Caddy needs it only while it fetches its certificate, and the one that serves an evening has none.)_
- The firewall's rule names Fritz's desk app, which opens the port and hands it to Caddy (C21), and port 443, and nothing wider. Neither program ever asks the router to open anything. Caddy's own control address is switched off. **(Caddy)**
- He counts what was turned away in an evening and tells you in a line. No address is kept. _(Tried on 31 December 2026: C25.)_

**What would keep every stranger's knock out of your home.** Only a door that isn't in your home. With the rented server in front, written above as the door not taken, strangers reach that machine, and this PC opens no port. With a private network app on every friend's device, nothing answers a stranger anywhere, but that is an app to install and not a link.

### C17. The cinema, tried first (S, with your say: ffmpeg is downloaded; nothing is opened)

After C0, and before any of the cinema is written.

1. **What your films are made of.** From Plex, for the films you would show: picture, width, sound and subtitles. Which of them would have an original rung.
2. **Your line.** It sends 460 Mbps by your word. What the laptop sends over the connection it will use for a film, for ten minutes, to somewhere far off. And whether your home has an address of its own on the internet, which the door you chose needs: the router's own address beside the one the internet sees.
3. **One film cut three ways,** by hand: the original repackaged, 1080p and 720p. How long each took, the disk used, and how his model answered meanwhile.
4. **Played from this PC to your own devices at home,** in Chrome, Edge and Firefox and on a phone. Does the untouched picture play, and in HDR where the screen has it? Is 5.1 heard? Does it play while it is still being cut? Does a change of rung keep the place?
5. **Discord's sign-in from a page of ours,** on a computer and from inside Discord on a phone. Does it come back with who you are, with no secret?
6. **Plex's own stream beside it** (C0's item 7), for the comparison.
7. **How far the two programs can be boxed in.** Started by the desk app with fewer rights than yours, can a stand-in still listen inside this PC and read one folder, and nothing else of yours?

It decides the rungs and the door, and whether the stage is worth it.

### What C17 found (28 December 2026)

Tried with ffmpeg 9.1 (gyan.dev's essentials build, its checksum the same in two places), Chrome and Edge on this PC, and *Sintel*, the one film in the library. For HDR, 42 seconds of it were made into a 4K HDR clip at 43 Mbps. Nothing was opened, and nothing was installed.

**It says yes, as far as it went.** The untouched picture plays, the rungs are quick to make, the line is wide enough, and Windows can box the cinema in tightly. What only you can try is at the end.

1. **The cuts.** His model was loaded all the while.

| Rung | First piece | The whole film (15 minutes) | On disk |
|---|---|---|---|
| Original, picture untouched | under 0.1 s | 2 to 3 s | 1.1 GB, as the film |
| 1080p at 8 Mbps | about 1 to 2 s | 53 s, 17 times as fast as it plays | 0.9 GB |
| 720p at 3 Mbps | 1.5 s | 30 s, 29 times | 0.3 GB |
| Sound, 5.1 as AAC | 0.3 s | 29 s | 43 MB |
| Sound, 5.1 without loss | under 0.1 s | 4 s | 0.6 GB |
| 1080p in ordinary colours from 4K HDR | 1.2 s | the clip at 7 to 10 times | |

   - So a two-hour film wants about seven minutes for its 1080p, and 12 to 17 from 4K HDR. An evening can start on the spot: the first piece is there in a second or two, and the cutting stays ahead of the film.
   - **A jump into a part not cut yet** gives its first piece in under two seconds, by starting a cut there.
   - **His model** wrote 95 words' worth a second beside the 1080p, and 101 to 110 alone.
   - **The card's slow spells reach the cinema too.** During the trial this laptop's card fell to a fraction of its speed for some minutes, as it has before, with nothing of ours running. The 4K HDR cut then went at three times the film's pace, and his model at 13 words' worth a second, against 17 to 19 alone. Still faster than the film plays, but one more reason for **Make it ready.**
2. **The browsers.**
   - **The untouched picture plays in Chrome and Edge,** with 5.1 sound arriving as six channels. The change to 1080p came without a gap, the film where it was. Eight pictures of 600 were dropped.
   - **4K HEVC in HDR plays in Chrome,** changes to the made 1080p without a gap, and looks right, if a little dark, on a screen that isn't in HDR. **Edge refuses HEVC on this PC:** it wants Microsoft's *HEVC Video Extensions* from the Store. A friend on Edge without them gets the 1080p.
   - **Neither plays Dolby or DTS sound,** nor says it can play Dolby Vision, as the tables above have it.
   - **Sound without loss plays,** in Chrome, but the room a browser keeps for sound held 18 seconds of it and not 45. Not worth it: AAC at 384 kbps it is.
   - **A film plays while it is still being cut,** from its start, in both.
3. **The line.** Over Wi-Fi the laptop sent 348 Mbps for a minute, never under 315 in any second, and other traffic wasn't slowed. By the sums above, that is ten at the original up to a width of 27 Mbps, six at a disc's widest 40, and of a 4K disc's own picture five at 50, three at 80 and two at 100. A cable to the router would come nearer the 460.
4. **The door you chose can work.** Your home has what a forwarded port needs. Whether your provider lets port 443 in stays C21's first check.
5. **Discord's sign-in without a secret** is documented now for any application: the exchange takes the application's public number and the proof made for that sign-in **(Discord)**. The sign-in itself waits for you.
6. **The box holds.** A stand-in was started in the kind of box Windows makes for Store apps, without an administrator's rights, and from an ordinary terminal as well.
   - It could read and write its own folder. It could not list your home folder, open Fritz's memory or your films, read or end another program, start one, or reach the internet, your router or Ollama.
   - **Windows also keeps this PC's own programs from reaching into such a box.** What works: whoever starts it opens the listening door first and hands it in. A knock from outside the box was then answered.
   - **ffmpeg works in it too,** graphics card included, with the film handed in already open. So it needs no rights to your library.
   - **Given the internet, the box could reach your router as well.** So the cinema gets no network at all.
   - A looser box, for a program that needs the network: your files and the other programs are as shut, and the network is open. That is the one for Caddy. **(untried** with Caddy itself**)**

**What it changes**

- **Fritz makes the exchange with Discord, not the cinema.** The cinema hands him the code and the proof, and he answers with who it is. The cinema then never speaks to the internet by itself. While he is being restarted a film plays on, and somebody new waits at the door.
- **Fritz calls the cinema, never the other way about,** since nothing leads out of the box. He keeps a line open to it, and it asks over that.
- **C18:** the desk app opens both doors and hands them in. The box wants to be allowed to read the folder his Python lies in, and nothing else.
- **C19:**
  - Picture and sound are cut in one go, or shifted by a known amount. Cut apart, the picture came 83 to 125 thousandths of a second after its sound.
  - Pieces are as long as the film's own key pictures allow: 1 to 12 seconds here, not an even six. Every rung is cut at the same places, or a change of rung stumbles.
  - ffmpeg can't replace its list of pieces while a browser is reading it, on Windows. So the cinema writes the list it serves, and nobody reads ffmpeg's.
  - The colours of a 1080p made from HDR came out a little flat. The way they are turned down is worth choosing by eye.

**Left to try, with you**

- An iPhone, an Android phone and Firefox, on your home network. It opens a page of ours to your home for as long as the trial lasts, and Windows asks you once.
- The real sign-in, on a computer and from inside Discord on a phone. You add one address to his application in the Developer Portal for it.
- A screen in HDR, and Edge with Microsoft's extension.
- Your own films: what they are made of can only be read once they are in the library.

### C18. The program and its talk with Fritz (M)

_Built 28 December 2026: the program in `cinema/`, Fritz's side in `cinema_line.py`, and the desk app's in `cinema_host.rs` and its box, `cinema_box.rs`. The three were tried together on the owner's PC: started in the box, an evening opened and ended by its hour, stopped, and started again at the same doors. That was from a test, with a small pack, and not yet from the installed app. It is off, and has no switch until C24. What was settled in the building:_

- _**Not a byte without the word, at either door.** Whoever comes without it, or with what is no request at all, is hung up on. That holds for the page as well, before the web server that will stand in front of it._
- _**What the cinema says is a stranger's word to Fritz.** It will answer the internet one day, so he takes from it only the few shapes he knows, each checked. Anything else, or an answer to nothing he asked, ends the line._
- _**The word is never said, only proven.** While the cinema is off another program could be at its port, and Fritz calls there. So each proves to the other that it knows the word, with a proof good for that one line._
- _**Python's usual loop on Windows won't do for a door.** It shuts one for good when somebody hangs up before he is let in, and says nothing of it: a few broken-off calls in a row were enough. The cinema runs on the other loop, which can hold 511 lines, so it takes 200 at the page's door and hangs up on whoever asks for nothing within ten seconds._
- _**It knows its evenings and nobody's name.** A room has the film's title, Discord's numbers of who may come, and an hour. All of it is in memory alone. Neither a title, nor a number, nor a link is in its log._
- _**The desk holds the doors only until the cinema has them.** So somebody who knocks while it is off is refused at once. The doors keep their numbers for as long as the desk runs, as Fritz is told of his only once, when he starts._
- _**Windows' mark on the folders stays.** To let the box read Python's folder and the cinema's, both are marked with its number, once: about a second for 20,000 files. The box itself is unmade each time it ends._
- _**Nothing runs for it while nothing goes on.** Fritz looks once as he starts. After that a line is open only once he has had something to say, and he calls again only while an evening is on._
- _**A brain run by hand has none,** and neither has a desk app built without a brain beside it. The owner's own Fritz is both, so C24 has to settle how he gets it: his brain run by the desk app, or the word handed over the line the two have already._

The package, its two listeners, rooms held in memory, the word shared through the desk app, and the desk app starting and ending it. Nothing answers the internet yet. Tried in tests: no request without the word is answered, and nothing of the brain's is imported. A brain run by hand, without the desk app, has no cinema at first. The desk app starts it boxed in, as C17 found: it opens the two doors itself and hands them in, and the cinema has no other way in or out.

### C19. The film's rungs (L)

_Built 29 December 2026: what a title is made of and what it will offer (`plex_client.py`, `film_offer.py`), the cutting (`cinema/`), and the converter's row in Settings › Plex (`converter.rs`), which is there while the cinema is on. Tried in the real box with *Sintel*, 14 minutes 48 of it: the original's first piece after a tenth of a second, all there is to choose from after 4 to 10, a jump of ten minutes in a second and a half, and the whole of it cut in 36 seconds. Tried too with four clips made to be awkward: HDR in H.265, an interlaced DVD's, a recording whose clock starts late, and AV1. Every piece began where its list says, to a third of a thousandth of a second. In Chrome and Edge the picture shown was the film's own at that moment, with the original, with the made 720p, and across a change from one to the other. What was settled in the building:_

- _**The film is never named to the cinema.** Fritz looks up its file, checks that it lies in a folder of Plex's libraries, opens it for reading and hands it in open. The cinema has Plex's number for it, its size, its length and its tracks' names._
- _**Three lanes, each with a converter of its own:** the original with the subtitles, the sound, and what is made. Each begins wherever somebody wants to watch and fills the gap after. They fit together because every time in them is the film's own, and what is made begins its pieces at the original's key pictures._
- _**The original is always there where a browser can take it:** H.264, H.265, AV1 and VP9 as most films have them. Not interlaced, and not colours stored finer than a browser reads: for those, 1080p and 720p are made. A film in Dolby Vision alone isn't offered at all. Its colours are Dolby's own, and what ffmpeg made of them would be green and purple._
- _**What is made:** 1080p at 8 Mbps and 720p at 3, never larger than the film, and no 1080p where the original is as good as one. The graphics card does it, and the processor where the card can't._
- _**The sound** goes out in its five channels with the original, and in stereo with the rest. Six tracks at most. One that can't be read costs only itself._
- _**A jump is read from a little before.** Some recordings can be begun anywhere, and be read only from their next key picture on. Begun just where it was wanted, one lost eight seconds at every jump._
- _**A recording that drops out goes on after it.** The list says where the hole is, for the player to pass over. (At first it joined the hole to the piece before it, until C23 showed that a player then puts all that follows four seconds out.)_
- _**Whoever waits for a part that isn't cut yet has a turn,** one after another, and each has one such part at a time. So somebody who jumps about holds the others up and can't stop them._
- _**Whoever takes nothing for 30 seconds is hung up on,** and all of an evening's lines are cut as it ends. A phone that fell asleep in the middle of a piece would else have kept the whole film on the disk._
- _**Subtitles** that are text and lie in the film. Those that are pictures, as on discs, and those in a file beside it aren't offered yet; Fritz can say so._
- _**HDR's colours, turned down:** six ways were compared with a film whose right colours are known. The one taken keeps all up to an ordinary screen's white as it was and rolls off only what is brighter. C17's had made everything darker._
- _**The disk:** he begins none that would leave less than 10 GB free, counting what the films under way still want. Four films at most. One goes when its last evening ends, after three days in which nobody watched it, or with the cinema. What a power cut left goes at the next start._
- _**The converter** is ffmpeg 9.1, one file of it, from the page on GitHub where its Windows builds are published. The box may start programs now, and they are in the box with it: thirteen at most, itself among them._

_Not tried: a film of the owner's own, a disc's 4K among them; whether Plex says "interlaced", "HDR" and "Dolby Vision" in the words expected, which are written from knowledge, as its own page on them couldn't be read; subtitles on time in a browser, which wants C23's player; and a PC with no graphics card of NVIDIA's beyond the tests. Nothing of Fritz's asks for a film yet: that is C24._

- Reading a title's make-up from Plex and saying what it will offer: C7's first part, with its converter's row in Settings › Plex.
- Cutting the original, the made rungs, the sound tracks and the subtitles. Playing while cutting.
- The disk check, the folder, and the clearing up.
- Tried in tests with a stand-in for the converter. Then for real, with three films of different make-up.

### C20. Who is at the door (M)

_Built 29 December 2026: the door in the cinema (`cinema/guests.py`, `page.py`), and Fritz's half of the sign-in (`discord_sign_in.py`). Tried in a real browser on this PC, with a stand-in for Discord at another address: turned away as somebody who isn't named, let in as somebody who is, and let in again by the link alone afterwards. What was settled in the building:_

- _**The link leads to Discord's question and no further.** Whoever opens it is told that this is a private film evening, and neither the film nor anything else of it._
- _**A sign-in ends in the browser it began in,** within ten minutes and once. So nobody can be signed in as somebody else by an address they were sent. The other way round, a stranger could send a friend of yours the question they were to answer themself, and then ask them for the address they ended up at. So nobody ends up at one: whatever comes of a sign-in, the browser is sent on at once to an address that opens nothing._
- _**Nothing is kept of a sign-in under way.** The browser holds a random value, and what has to match it is worked out from a key of that evening's. Whoever has the link can begin as many as they like, and fills nothing with it._
- _**Fritz asks Discord, with no secret of his application's,** and tells the cinema a number, "nobody", or "later". He takes 100 codes in ten minutes, as Discord shuts out an address that keeps coming with codes that are none, and the cinema hands him no more than that. Somebody who has the link and isn't named could use those up, and keep the others waiting at the door. Those who are in already notice nothing._
- _**Discord's token is used once and forgotten, and not revoked.** Revoking one ends all that person ever allowed the application, on their other devices too. **(Discord)** Who has said yes once isn't asked again at the next evening._
- _**The pass is a cookie for one browser and one evening.** No script can read it, no other site's page sends it along, and no neighbour of the address can have set it. The cinema keeps its digest alone._
- _**The list can change while the film runs.** Whoever is taken off is out at once, in the middle of a piece too, and whoever is added may sign in._
- _**What one person has:** four browsers, the oldest going when a fifth signs in; twenty-four requests at once (sixteen, until C25); and five times all there is of the film. A cookie that somebody copies out of their own browser for a friend works, and uses up theirs. Nothing on a page can prevent that, as it can't prevent them showing the friend their screen._
- _**A person is one of those who wait** for a part that isn't cut yet, however many devices they have, and it is what they asked for last that is made._
- _**His door has to be told him:** his application's number and the address the cinema is reached by. Until C21 and C24 give him one, he opens no evening._

_One reader who hadn't written it went through the door and found no way in for somebody who only has the link. What they did find was mended, with a test each: a neighbour of the address could still have planted a cookie, with a blank before its name that Python skips and a browser doesn't; codes made up by the thousand would have washed out Fritz's log; and somebody who asked and took no answer kept their line for good. Then each defence was broken on purpose, and a test noticed every time. In the real box, somebody named came in, somebody else didn't, and Sintel was cut behind the pass._

_Not tried: Discord's real sign-in, on a computer and from inside Discord on a phone. For the computer, `python scripts/try_cinema.py sign-in` opens the door to you alone, on this PC, for ten minutes. It wants `http://127.0.0.1:8377/back` among the application's redirects for as long, which is yours to add._

Discord's sign-in, the list, the pass, and the check on every piece. How many lines one person has at once, and that each of them counts as one where a film isn't cut yet (C19). Tried in tests with a forged code, a borrowed pass, a pass from another room, a link opened by somebody who isn't named, a guest taken off the list in the middle of a film, and an evening that has ended.

### C21. The door (M, with your say: Caddy is downloaded, and a port is forwarded on your router)

_Built 29 December 2026, with your say for the download, and a name from Duck DNS by your choice: the door (`cinema_door.rs` in `desktop/src-tauri/src/`), its name (`door_name.rs`), the firewall's rule (`door_rule.rs`), the fetch of Caddy (`web_server.rs`), the cinema's side of it (`cinema/side_door.py`), and the rows in Settings (`Door.tsx`). It opens no port until you have done your part. What was settled in the building:_

- _**The desk app opens the port, and not Caddy.** It hands it to Caddy as it is, and closes it when the evening ends. So Caddy has no say in where it listens, and a Caddy that has died leaves nothing behind that somebody else could answer at._
- _**So the firewall's rule names Fritz's desk app and port 443,** where this plan said Caddy. It is made and taken away only at your click, and Windows asks you each time. Without it the door doesn't open: Windows would then ask by itself, and make a rule for every port._
- _**The two boxes meet at a file.** Windows lets no boxed program call a port of this PC, which is as well: Caddy can reach none of your other programs. The way on to the cinema is a socket whose address is a file, and only those two may touch it._
- _**Caddy asks for the word before anything else** and closes on whatever comes without it, unanswered, with an evening on or not. An address that came through is still the cinema's to judge, by the pass and the list. Caddy says neither its name nor its kind in any answer that goes through._
- _**He tells Caddy everything as it starts,** and nothing of it is in a file, a log or a command line. A second evening's word means a new start, and the guests of the first notice a hiccup of about half a second. An evening that ends takes its word with it at the cinema, at once._
- _**The name leads here while the door is open,** told to Duck DNS as it opens and every five minutes after, since a home's address changes. Your key to it lies sealed on this PC, and Settings never shows it again._
- _**The Caddy your friends meet has no network at all.** One that may call out can also reach your router and whatever else is at home: tried, on a network that Windows calls public. So there are two, each in its own box and never at once. One fetches the certificate: it can call out, has no way to the cinema, and answers nobody. The other serves: it has the certificate to read and the way to the cinema, and no line of its own, neither to the internet nor to anything in your home._
- _**The certificate is kept** from one evening to the next, and another is fetched as the door opens once this one falls due: about every other month, for some seconds. Where none is to be had, the old one serves for as long as it lasts. Let's Encrypt gives five a week for a name, so throwing it away each time would soon leave the door shut._
- _**Trying it needs no evening.** *Open it* opens the door for five minutes, with one page that says so and nothing else, for a phone with its Wi-Fi off. It needs no cinema either, so it can be tried from your own desk, beside the Fritz you run by hand, once `cinema.on` is set in the desk's settings file. An evening that begins in the meantime closes that page._

_**What a stranger still gets out of it.** Nobody without the word reaches the cinema. But Caddy has to read before it can judge, and some answers of its own can't be switched off: one line to whoever speaks plain HTTP to the port, that it wants HTTPS; and, to whoever knows the name, a bare "400", "431" or "501" to what is no whole request, and an empty "200" to one odd question about the server itself. Under any other name, or none, they get a TLS alert and no certificate. So a stranger who scans your home's address during an evening learns that something speaks HTTPS there. Between evenings they learn nothing._

_Tried on this PC with the real Caddy and the real cinema, each in its box, at a port that only this PC can reach, and with a certificate of Caddy's own: the link was answered a quarter of a second after the evening began; without the word, with a wrong one and with one that had run out, the line was closed; the page, the sign-in's refusals and the clock's line all came through; and neither the word nor a knock was in any log. From its box Caddy reached Let's Encrypt and trusted it as it should. It got a certificate through the handed-in port, too, from a stand-in for that office. A program in the box that serves reached neither the router nor the internet; one in the box that fetches reached both. Started anew twelve times under some 52,000 knocks, it closed on two to six callers each time, all within a fraction of a thousandth of a second, and nobody waited longer than half a second._

_One reader who hadn't written it found no way in without the word, and no way for the port to stay open after an evening or a try. What they did find was smaller, and was mended, with tests: the page of a try went on answering for the rest of an evening; a door that had been given up, as another program had the port, couldn't be opened again from Settings; one that waited for Windows' rule didn't notice when that was seen to in Windows' own window; "in a few days" was said where Let's Encrypt waits an hour; a rule of Windows' for some callers alone was taken for the one it needs; the signer's own visits were counted as strangers; a failed renewal read as if nobody could come in; a program the desk started in just the wrong moment could have kept the port; a button did nothing while Windows was asking about the rule; and a question to GitHub that had failed wasn't asked again for most of a day. Then each defence was broken on purpose, and a test noticed every time._

_Not tried, as each needs you: Let's Encrypt's own certificate, Duck DNS, the firewall's rule, your router, and a phone on mobile data. So whether your provider lets port 443 in is still not known. An evening with a test clip, from a phone, waits for C24 as well: until then Fritz can't open one._

_Set up with you on 30 December 2026, a step at a time in Settings: the name, the rule, the router, Discord's address and your line. Let's Encrypt gave its certificate at the first try, the test page opened from outside your home, the door shut by itself after its five minutes, and nothing of what had knocked in the meantime reached the cinema._

- **The steps, shown in Settings:** port 443 on your router to this PC, and the rule for Windows' firewall. The forwarding is yours to do. The rule names Caddy and that port, and nothing wider.
- **Caddy,** fetched at your click, started when a room is made and stopped when the evening ends. The cinema writes its settings: one name, that evening's word, one place to pass requests on to, and nothing else. Whatever comes without the word is closed on, unanswered. Caddy's own control address is off, and it runs boxed in, as the cinema does.
- **The name,** and what keeps it pointing at your home.
- **The check in Settings,** made from outside, by your phone on mobile data: with an evening open the door answers that evening's link and closes on everything else, the bare name and the bare address among it. With none open it answers nothing at all.
- Tried for real with a test clip: fetched from a phone on mobile data by somebody on the list, refused to somebody who isn't, closed on for somebody without the link, and the port dead afterwards.
- The rented server in front isn't built.

### C22. The clock (M)

_Built 29 December 2026, before C21, which wants your say: the clock (`cinema/clock.py`), the socket that carries it (`cinema/in_step.py`), and the page's half (`desktop/src/cinema/inStep.ts`), which C23's page will use as it is. What was settled in the building:_

- _**A start is one moment for everybody,** three tenths of a second ahead, so that word of it is with them by then. It waits for whoever could play before and can't yet from the new place, for five seconds at the most, and for the same person only once._
- _**A guest who stalls stops nobody.** They catch up by themselves: up to a second behind by playing up to 5% faster, further out by a jump to where the film will be once their player is ready. The page learns how long a start and a jump take on that device, and after two jumps that came to nothing it shows what it has before it tries another: on lines that barely carry the film it had a picture for 96 to 109 of the first 120 seconds. With *wait for everyone* on, the film stands for them, for 30 seconds at the most. A gap of under half a second, or a jump to catch up, stops nobody even then._
- _**Where the film stands, everybody has the same picture before them.**_
- _**Hosts hold the film.** The guests may, too, once a host lets them. The two switches stay the hosts'._
- _**The film stops by itself where nobody has been there for a minute,** at the place they left. The same goes for this PC falling asleep._
- _**The clocks needn't agree.** A page asks what time it is here, every ten seconds, and takes the quickest answers for the truth. One that comes three seconds late does no harm._
- _**A lost line is opened again,** and the film runs on meanwhile. Whoever has stopped it for themselves, or whose phone has for a call, is left alone until they come back. Where the line can't be opened again and again, the page hears of it: C23's then looks whether there still is an evening._
- _**The socket is behind the pass, and only our own page may open it:** another site's could otherwise do so from a guest's browser. Without the evening's word it is hung up on like anything else, a broken handshake too. One page may say so much in a second and no more, in whole messages alone, and one that takes nothing it is sent holds up nobody. Whoever is taken off the list has no hold on the film from that moment. The review found that a stranger could have shut the door for everybody with two hundred broken handshakes; each is now forgotten at once, and none of them writes to the log._

_Tried in three ways. By itself, with pretend players: twelve guests for half an hour, on slow and uneven lines, with one or another running dry all the time: whoever had no trouble of their own was within about a twentieth of a second of the others, start to end. Over real sockets, for a minute: fifty at once, three whose lines broke again and again, and one who never took a thing (`python scripts/try_cinema_clock.py`). A few seconds after a start or a jump, nine in ten were within seven hundredths of a second of the middle; a guest who hears late that the film runs may be off by more for some seconds. And in the browser of the desk's own kind, four players of *Sintel* side by side, one on a slow line and one who came late: within 41 thousandths of a second of each other after a start, a jump and a stop. Where the film was held back from one of them for five seconds, the other three stayed within 5 thousandths, and it was with them again after nine seconds, by itself; with *wait for everyone* on, they all stood at the same picture until it came. In its box the socket opens for a guest, and not for a stranger._

_Not tried: Safari, an iPhone or an Android phone, and lines over the internet. C23 has them, with its page._

The clock and the socket that carries it. Tried with many pretend guests on slow and uneven lines: how far apart they drift, and that a stalled guest stops nobody.

### C23. The cinema's page (L)

_Built 29 December 2026: the page (`desktop/src/cinema/`: `Page.tsx`, its player in `projector.ts`, which picture to fetch in `rungs.ts`), built with the desk app's pages into `cinema/site/`, which the installer carries and the cinema serves (`cinema/page.py`). It uses one new package, hls.js, with your say. What was settled in the building:_

- _**Everything it needs comes from the cinema:** seven files, about three quarters of a megabyte, letters and licences among them. The page's own rules forbid it to fetch from any other address. Somebody who only has the link gets the door's look and none of the program._
- _**The best picture that goes, by itself.** The page asks the browser what it plays, measures the line by its own arrival and then by every piece, and changes over without a gap: down before the film runs dry, up again once enough of it is here. One that failed is left alone for half a minute, then longer. Whoever picks a picture by hand keeps it. hls.js has a choice of its own, which never goes from one kind of picture to another, and that is just what the original and the made ones are to each other._
- _**Why somebody hasn't the original is said beside the choice.** Edge plays H.265, which is what 4K films come in, only with an extension of Microsoft's, and the page says so._
- _**A host's button is everybody's, and a guest's their own.** A guest who stops the film for themselves is told where the others are, and has one button to be there again. The page's state is one line in plain words: whom a start waits for, that the film is being fetched, that the cinema doesn't answer, that the evening is over._
- _**How many are here, and not who.** The cinema is told no names, only numbers. The poster is left to C24, as Fritz has to hand it in._
- _**Where a film is broken** the page goes on behind the hole and waits there for the others._
- _**Sound tracks and subtitles keep their choice** from one picture to the next, and the loudness is kept for the next evening._

_Tried in Chrome, Edge and Firefox on this PC, all three in one evening, with clips made for it: a clock in the picture, a tone that says the second, and 4K in HDR. They were within some 40 thousandths of a second of each other and never stopped for want of film. The sound was in its place to about 40 thousandths, too, and the subtitles in their second, before and after jumps and changes of picture. 4K in HDR played as it is in the file in Chrome, without a dropped picture. On a line throttled below what the original takes, all three went down and came up again without a stop. With the line gone for 40 seconds, the film ran on from what was here and was in step again about twelve seconds after it came back. Whoever joined a second after the cutting had begun, and jumped to where nothing was cut yet, waited about a second. In its real box the cinema serves the page to whom it has let in and to nobody else._

_The trial found five faults, each mended with a test. The page's clock asked for the time without end in a browser that tells it only to the millisecond, so that Firefox was sent away: that was C22's. A change to a smaller picture threw away all the sound that was here. A hole put the sound four seconds out. A piece that was gone was asked for again without a pause. And Firefox was offered a 4K picture it can't play._

_A review of it found thirteen more, all mended, most of them where a line or a device is weak. A device that dropped pictures of the original was sent down twice and then back to it for good. A picture that broke the player before it was ever shown was asked for again and again. An arrow key that was held down sent everybody jumping thirty times a second, until the cinema put its host out; now the first jump is said at once and the last once the key is let go. A jump that was lost with the line would have taken everybody backwards at the next. And whoever stood behind a hole wasn't told why, and couldn't stop it for themselves. One of the clock's own tests failed by chance, once in eighty runs, and doesn't any more._

_**An iPhone needs iOS 17.1**, of October 2023, and the page says so to an older one. What such a one plays by itself has no choice of sound or subtitles, and no word of what went wrong._

_Not tried: Safari, an iPhone, an Android phone and the real Discord sign-in, which all need you; lines over the internet; Firefox where Windows can play H.265; and full screen, which the browsers I tried refuse to any page while nobody sits at them._

The page as described, built ahead of time into files the cinema serves. Tried in the three browsers and on two phones, with a film of each kind.

### C24. Fritz's side of the cinema, and Settings (M)

_Built 30 December 2026: an evening opened from a film's card (`discord_cinema.py`, over `cinema_films.py`), and *The cinema* in Settings (`Cinema.tsx`). What was settled in the building:_

- _**The cinema is beside *I'll show it*,** in a message of its own under **Watch together**, for you alone. It says what the film goes out as, how much of the disk it takes, and to how many at once your line carries the picture as it is._
- _**Open the cinema** has the door opened first, and only then makes the thread and calls anybody. If the door doesn't open, nobody has heard of it, and he tells you why in a line. The thread is private, and only he can add somebody. The card says that it is on, by invitation, and never the link._
- _**Whom he calls,** he calls once. Somebody you add later is called then, and somebody you take off the list loses the film at once, not only the thread._
- _**He looks whether Discord knows the door** before he opens it. If the address for its sign-in isn't on his application's page yet, he gives it to you to add there. The door's rows in Settings have it, too._
- _**After a restart the cinema is believed, not he.** An evening it no longer has is over on the card, and one that he doesn't know is ended. He compares the two at each new line to it, so an evening opened or ended while the line broke is put right as well._
- _**One evening at a time in a server,** and none while another is being opened, whichever old message of his is pressed._
- _**The disk you give it** counts a film that is still being cut by what it will take, not by what it takes now._
- _**/forget reaches an evening that is on.** Whoever has themselves forgotten may come no more, and one that they opened is over._
- _**The name of its links stays** while an evening is on: whoever has the link would find nobody._
- _**The desk app runs the cinema it carries, whoever runs the brain** (question 19). It tells the brain where, and by which word, over the line the two have already: only a brain on this PC, and only from your own desk. The default said that the desk app would find the cinema in his folder. It doesn't: a brain could then name it a program to run, and Windows' box would have to be let into the Python you use yourself. So a copy built without a brain is given a small pack of the cinema's own, 47 MB, by `build_brain_pack.py --cinema`._
- _**Your line's speed is what you say it is.** This plan said "as measured", but measuring it takes a service outside, and he asks none by himself. The same row holds how much of the disk the films may take._
- _**The film's poster** is on the page before the film begins, for those who have been let in._

_Tried on this PC with the real cinema in its box, from that small pack, and the real Caddy: *Watch together*, *Make it ready*, *Open the cinema* and *End the evening* were pressed on a pretend Discord, with a pretend Plex and a test film of 70 seconds. The film was cut in about ten seconds, somebody named came in by the link from the thread and was sent it, somebody else was turned away, and afterwards the link was dead and nothing was left on the disk._

_Read once by a reviewer, who found no way in for somebody who isn't named. A second evening opened from an old message lost the first, which stayed open: that and thirteen smaller things are mended, each with a test._

_Not tried: the real Discord, neither the thread nor the sign-in, and everything C21 left to you._

- **Open the cinema** and **Make it ready** on the card, for you alone. The private thread, the button, and **End the evening.**
- Settings › Plex gains *The cinema*: its switch, the door's state, your line as measured, the disk it may use, and how many came last time.
- When the cinema isn't running or the door is shut, he says so in a line and offers the shared screen.

### C25. The cinema made safe, and one real evening (M)

_The first half done 30 December 2026: four readers who hadn't written it went over the door, the cinema's program, Fritz's side and an evening from its beginning to its end, and a fifth tried to refute what they had found. None of them found a way to the film, or to anything else, for somebody who only has the link, who only knows the name, or who isn't on the list. They found 32 smaller things. One turned out to be none, and the others are mended, or said where Windows leaves nothing to mend. What weighed most:_

- _**The box didn't hide your screen.** Windows' box for apps keeps a program from your files, your network and your other programs, but not from what is on the screen, the titles of your windows and what you have copied. Now the cinema and Caddy are started as nobody who is signed in here, and have their windows where nobody looks: the screen, the clipboard and the windows are shut to them. Looked at from within, before and after. GitHub's machine, which runs the tests as an administrator, then found the one way left: Windows opens the screen to administrators too, so it was still open wherever the desk is started as one. That way is taken from them as well._
- _**Whoever only had the link could shut the door for the others,** without being let in themself, by asking for the page's small files without a pause: 130 of 164 of a guest's requests were turned away. Each line is good for one question now, and those without a pass share a small number of them. The same attack again: none of 166._
- _**A guest could stop everybody's film** with a flood of tiny messages on the clock's line. It is hung up on before it is taken apart: a piece of the film took 0.03 seconds during the flood, and nearly 7 before._
- _**A film file made to do harm** could fill the disk, or keep a converter busy for good. Now what is written has a limit, so has the memory of each converter, and one that writes nothing for a minute is ended and another way tried. A file that breaks off early, or whose picture no player knows, is said to be broken._
- _**Taking somebody off the list** by `/plex remove` or in Settings left them in an evening that was on. It puts them out at once now. A change that the cinema didn't hear is told to it again as soon as it answers._
- _**"The evening is over"** is said only where it is. Where Fritz isn't running, Settings says that an evening is still on and how to end it. Where the desk app was ended by force, he notices within half a minute, and no longer after six hours._
- _**The goodbye** came through to nobody, as the door shut first. The door gives it two seconds now. The same two pass where it begins anew: for a second evening, and after a certificate was fetched. Nobody is called before it is open again._
- _**This PC stays awake** for as long as an evening lasts, where it is plugged in. On battery, Windows lets it sleep all the same after some minutes: Settings says so._

_**One act ends it.** *End the evening* on Discord, *End it* in Settings, switching the cinema off and quitting the desk app each close the room at once: the link, every pass, and the pieces that are on their way. The film goes, and the port shuts within two seconds. What a browser has already fetched plays on, for 45 seconds at the most, unless the goodbye stops it first. Stopping Fritz alone ends nothing._

_**What the box can still read:** Windows' own files, the names of the programs you have installed, and much of Windows' registry, with the environment variables you have set for your account and the names of files lately opened. There is a stricter box, and neither Python nor Caddy runs in it. So no key belongs among those variables. The cinema and the Caddy your friends meet have no way to send anything out but to those who are connected to them._

_Then the new defences were broken on purpose, one by one, and a test noticed each. The live checks ran again with the real Caddy, the real cinema in its box and a real film; new in them are a request that never ends, a certificate signer's question from a stranger, and whether a guest hears the goodbye._

_**A trial evening with you, 31 December 2026,** with a free film and only you on the list:_

- _Your link played on your phone over mobile data and on your PC at home, both at once. Your router leads back in._
- _From outside, a guessed link and the bare name got nothing._
- _It ended by itself after its six hours. The room closed at once, the port was shut two seconds later, the film's pieces were gone, and its card and its thread were told._
- _118 calls were turned away at the door in those six hours. A few were these tries. The rest are most likely the programs that knock at every address on the internet: nothing is kept that would say. The cinema's log has nobody but you._

_**It ends sooner now.** The door stood open for hours after the film, for nobody. You chose that an evening ends by itself half an hour after everybody has left, built the same day. What was settled in the building:_

- _The half hour counts only once the film has run. Friends press a link when they are called, and leave again until it starts: that evening waits for them, up to its six hours._
- _A film that came to its end counts as left, even where a page still stands there: a tab somebody forgot keeps no door open. One that is paused with a page open keeps the evening on._
- _Whoever signs in, or presses play again, has the evening go on. A friend you ask late has half an hour to come. After this PC slept, those it cut off have the half hour anew._
- _Your panel on Discord says so. Fritz and the desk app have to be renewed together, as the cinema has a new word for him (its talk is version 5)._

_Tried on this PC with the real cinema and a real film, the half hour made three seconds: it stayed open before the film ran and while it was watched, ended once the last one had left, and the card, the thread and the link knew it._

_Not tried yet: a link passed on to a real Discord account that isn't on the list (only with pretend ones), the bare address from outside, and *End the evening* pressed on the real Discord. And the evening itself._

- The whole of the cinema read by somebody who didn't write it, before any friend is let in.
- The door tried from outside as a stranger would, before any friend is let in: by the bare address, the bare name, a guessed link and a link passed on. And from inside the two programs, what of this PC they can reach.
- One word that ends it: the room closes and every address dies.
- Then one film night with the ten, and what it taught.

### What would stop the cinema

- C17 shows that browsers like your friends' don't play the untouched picture, or that the laptop sends far less than your line's 460 Mbps. The made 1080p is then all they would see, and stage 2 gives that for less work.
- Your provider gives your home no address of its own on the internet, and a rented server in front isn't wanted.
- A stranger's knock reaching a program on this PC at all, turned away or not, is more than you want. Then the door is the rented server in front, or the shared screen stays.
- Discord's sign-in doesn't work from inside Discord on a phone, and neither opening the link in the phone's own browser nor a link made for one person will do.
- Film nights turn out to be rare, and the shared screen does.

### What the cinema comes to

- **To build:** large. Nine slices, two of them large: the rungs and the page.
- **Each month:** nothing, with the forwarded port. A name for your home's address, which can be a free one.
- **Each evening:** a minute or two before the original plays. Ten minutes or more for each made rung, beforehand or during the first minutes.
- **What it takes the place of:** stage 2's built slices (C7 to C9) and the straight road (C16). It is also most of what stage 4 would need.
- **Plex's terms.** The cinema reads names and file paths from Plex and plays the files itself, as any player of your own files could. I read that as clear of the terms' line on doing what a Plex Pass sells. My reading, not a lawyer's. The cinema needs no pass. A pass is still what lets a friend watch in Plex's own apps from outside your home, for a disc's own sound.

## Design, stage 4: the same room inside Discord

Planned in outline. It is built only if the cinema has been lived with and Discord's frame is still wanted: the film over the voice channel, with no browser tab. It begins with a trial, C10, that can end it early.

**With the cinema built, most of this stage is there already:** the program, the film's rungs, the clock and the page (C18, C19, C22, C23). What it adds is Discord's side, the proxy's signature in place of the sign-in at the door, the page inside Discord's kit, the pipe through Discord's proxy, and Discord's gate.

### What an evening looks like

1. You open the evening on the film's card: **Make it ready** beforehand, as at the cinema, then **Watch here**, naming the voice channel.
2. In that voice channel's own chat his card gets a button, **Watch here**. A named friend who is in the voice channel presses it.
3. Discord opens the room over the voice channel: on a computer in the middle of the Discord window, on a phone across the whole screen. The call carries on underneath. Nobody leaves it.
4. The friend sees the poster and one button, **Join the film**. That tap is needed: browsers play no sound before one.
5. The film starts where everybody else is. You hold play, pause and seek. Each friend has their own volume, subtitles and picture quality.
6. Shrunk to a corner while somebody reads the chat, the film keeps playing.
7. When you end the evening, or everybody has left, the room is gone and so are the film's addresses.

Somebody you didn't name who finds the room gets a page that says it is by invitation, and no film.

### What it adds to the cinema, and what it doesn't

- **Inside Discord.** No browser tab and no second window. The call and the film are in one place, on a phone too.
- **A stricter guest list.** The cinema checks who somebody is. Here each piece of the film is handed only to a person you named whom Discord says is in the room at that moment.
- **Nobody's address is shown.** Discord's proxy stands between your friends and his server. He never learns where a friend is, and they never learn where the film comes from. **(Discord)**
- **Not sharper.** The picture is the cinema's, rung for rung. Whether Discord's own app on a phone plays the untouched picture: **(untried)**
- **Not cheaper.** It needs the cinema's door, under one steady name.
- **Discord's gate,** which the cinema hasn't: each friend in the larger server has to be named a tester.

### The parts

**Discord's side, set once.**

- Activities are switched on for Fritz's own application, the one his bot already is. It stays unverified and private.
- One mapping in the Developer Portal: whatever the room asks for goes to one steady host of ours. **(Discord)**
- Web, iPhone and Android are each a tick box. **(Discord)**
- Switching Activities on adds a command, *Launch*, to Discord's App Launcher, which Discord would answer by itself. It is changed so that he answers it: he opens the room for a named person when a film is on, and says so in a line when none is. **(Discord)**
- Proxy authentication is switched on, as below. **(Discord**, in beta**)**

**Who is in the room.** Three things have to agree before a piece of film is sent.

- **Who is asking.** Discord's proxy can sign every request the room makes and say which Discord user made it, in which channel of which server. The signature is checked with the application's public key, by a package he already has. A signed pass lasts twelve hours. **(Discord**, in beta; its own example uses PyNaCl**)**
  - Should the beta be withdrawn or change: Discord's older sign-in for Activities. The page asks Discord for a code, the room's server exchanges it with the application's secret, and Discord says who it is. That secret would be sealed as his token is.
- **That they are in the room now.** He asks Discord, with his bot's token, who is in that running room and in which channel. Discord offers this for locking an Activity down. **(Discord)**
- **That you named them** in that server (C2's list), and that the room is in the voice channel you chose for the evening.
- A request with no valid signature gets nothing. Discord says its proxy passes such requests on as well, so each one is a stranger's until it checks out. **(Discord)**

**The room's server.** The cinema of stage 3, which has the rooms, the clock and the pieces already. Here it gains a second way in, for what comes through Discord's proxy.

- A room for each evening, found by the server and voice channel it was opened in.
- One clock for each room: where the film is, whether it runs, and since when.
- A socket to each guest for the clock, and the pieces of the film from the cinema's rungs. No other page, and nothing of the panel, the web chat or the desk.
- It learns no guest's address, only their Discord ID. The audit log holds who was let in and who was turned away, not what was watched.

**Keeping step.**

- The server's clock is the truth. Each guest's page works out how far its own clock is off, and so where the film should be.
- A little out, it plays a few percent faster or slower until it is right, which nobody notices. Far out, it jumps.
- Somebody who joins late starts where the others are. Somebody whose line stalls catches up, and the others aren't stopped for them. A switch, *wait for everyone*, for those who want that.
- You pause, play and seek. A switch lets guests pause too.

**The page.**

- One small page in his look: the film, who is in the room, subtitles, quality, volume.
- It uses Discord's kit for Activities (the Embedded App SDK), and a player for films in pieces (hls.js) where the browser has none of its own. An iPhone plays pieces by itself.
- On an iPhone the browser fetches the pieces itself, and the kit's rewriting of addresses doesn't reach those requests. **(Discord)** So the pieces have plain addresses beside the page, and the guest check rides on the proxy's signature, not on anything the page adds.
- Phones: the picture keeps clear of notches, turns sideways, and drops to the smaller quality when the phone says it is running hot. Discord's kit offers all three. **(Discord)**
- Two packages are new to the project. Both are built into the page ahead of time, and their licences checked first.

**The pipe.**

- Everything goes through Discord's proxy to one steady host. A film has to be plain web requests. Nothing else gets through. **(Discord)**
- That host has to check each guest. With the rented server in front, its web server asks the cinema about each request before it hands a piece over, through the line this PC opens outward. **(Caddy)** Still nothing of Fritz's runs there. With a forwarded port, the cinema answers directly. Storage that can ask nobody can check nobody.
- His server holds the room's clock, so in this stage the laptop stays awake for the film.
- Cloudflare's free tunnel stays out for the film.
- What Discord's proxy will carry isn't written: two hours at 5 Mbps for ten people, how large an answer may be, whether it keeps copies of pieces. One hobby project says it does keep them. **(untried)** If it does, a piece's address has to be unguessable and marked not to be kept.

**Discord's gate.**

- His application is unverified, so by Discord's rule the room opens in servers of fewer than 25 members. In your larger server each of the ten has to be an App Tester: your Discord friend, an invitation by e-mail to accept, and perhaps a switch in their own settings with the application's ID. Up to fifty. **(Discord)**
- Whether a tester can then open it in the larger server isn't said. **(untried)**
- If not: a small server kept for film nights, with the ten and him in it.
- Naming testers is yours, in the Developer Portal. He can't see who is one. He can show the steps, and who has got in before.

### C10. A room with a test clip (M, with your say: Activities switched on for his application)

Before anything else of stage 4. A page that plays a clip of our own making and nothing more, through the cinema's door (C21).

1. **The gate.** Can a tester open it in the larger server? Can somebody who isn't a tester? The same two in a small server. Does it open over the voice channel when the button is pressed in that channel's own chat?
2. **The film inside Discord,** on a computer, an iPhone and an Android phone. Does it start, does sound come after the tap, does it turn sideways, does it keep playing shrunk to a corner?
3. **The proxy.** Ten minutes at 5 Mbps to three people at once. Does anything slow, cut off, or come back from a copy the proxy kept?
4. **The signature.** Does it arrive on every request, an iPhone's pieces included, and does it check out? Does Discord's list of who is in the room agree?
5. **His commands.** Does bringing his commands up to date keep the *Launch* command, and does he get to answer it?
6. **Nothing else of his changes** when Activities are switched on: Public Bot stays off, and nobody new can add him.

A no at 1 with no small server wanted, or a no at 2 or 3, ends stage 4 there. A no at 4 means the older sign-in, and a harder page.

### C11. Who is in the room (M)

The check above as a part by itself: the signature, the pass's age, Discord's list of who is in the room, your list, the evening's channel. The application's secret sealed, if the older sign-in is needed. Tried in tests with forged, stale and borrowed signatures, a signature made for somebody else's application, a guest who left the room, and a guest taken off the list in the middle of a film.

### C12. The room's server and its clock (S with the cinema built, else L)

The cinema's second way in: rooms found by server and voice channel, with the clock, the socket and the pieces it already has. Tried with many pretend guests on slow and uneven lines: how far apart they drift, and that a stalled guest stops nobody.

### C13. The page (M with the cinema's page, else L)

The cinema's page inside Discord's kit, built ahead of time into files the cinema serves. Tried in a browser against a pretend Discord, and by hand in Discord on the three kinds of device.

### C14. Discord's side, and Settings (M)

- **Watch here** on the card, for you. Then the button under it, for the named.
- The *Launch* command, answered by him.
- Settings › Plex gains *The room in Discord*: its switch, the state of the door, the steps for naming a tester, and who has got in so far.
- Every refusal in plain words: not named, not in the voice channel, no film on, the door shut.

### C15. Made safe, and one real evening (M)

- The whole of stage 4 read by somebody who didn't write it, before any friend is let in.
- Limits on rooms, on guests, and on how much one guest may fetch.
- One word that ends it: the room closes and every address dies.
- Then one film night with the ten, and what it taught.

### What would stop it

- Discord's gate doesn't open in the larger server, and a second server isn't wanted.
- Discord's proxy won't carry a film.
- Ten e-mail invitations, and a setting on each friend's side, prove too much to ask.
- The cinema at its link turned out to be enough.

### What it comes to

On top of the cinema: Discord's side, the signature, the page in Discord's kit and the gate, which is perhaps a third of what this stage was first reckoned at. Built without the cinema, as it was first written: about as much work as C1 to C9 together. Discord charges nothing for it. It uses the cinema's door, at the same cost.

## Slices

| Slice | What | Size | Needs |
|---|---|---|---|
| C0 | Install, claim, library, links and a session tried on this PC. **Mostly done 28 December 2026**; the phones, a second account and your own films are left | S | Your say (given) |
| C1 | The brain's client and settings. **Built 28 December 2026** | M | C0 |
| C2 | Who may ask; `find_to_watch`; `/watch`; the card. **Built 28 December 2026** | M | C1 |
| C3 | Settings › Plex: install, sign in, claim, library, lists. **Built 28 December 2026** | L | C0, C1 |
| C4 | Updates, being away, diagnostics. **Built 28 December 2026** | S | C3 |
| C5 | Film night: the event, the usher, Plex's own; F40 under the same command. **Built 28 December 2026** | M | C2 |
| C6 | A room at a link, tried by hand | S | Two friends and an evening |
| C7 | A copy for the evening, from the file Plex names | L | C1; C6 choosing it; your say (a download) |
| C8 | Where the copy is fetched from | M to L | C7; your say (a door; renting a server is yours) |
| C9 | The room and its link | M | C6; C8 if a copy is fetched |
| C10 | A room with a test clip, inside Discord | M | The cinema lived with (C25) and its door (C21); your say (Activities switched on) |
| C11 | Who is in the room | M | C10 |
| C12 | The room's server and its clock | S with the cinema built, else L | C11 |
| C13 | The page | M with the cinema's page, else L | C10 |
| C14 | Discord's side, and Settings | M | C12, C13 |
| C15 | Made safe, and one real evening | M | C14 |
| C16 | Straight from Plex, through him (stage 2, in reserve) | M to L | C0's trial of it; C1; C9; a door (C8's server, or a port); your Plex Pass; your say |
| C17 | The cinema, tried first. **Mostly done 28 December 2026, and it says yes**; the phones, the real sign-in and your own films are left | S | C0; your say (given) |
| C18 | The cinema's program and its talk with Fritz. **Built 28 December 2026** | M | C17 saying yes |
| C19 | The film's rungs. **Built 29 December 2026** | L | C1; C18 |
| C20 | Who is at the door. **Built 29 December 2026**; Discord's real sign-in is left to try, with you | M | C2; C18; one address added to his application, by you |
| C21 | The door: a forwarded port. **Built 29 December 2026**; the port, the name and a phone from outside are left to try, with you | M | C20; your say (Caddy is downloaded; the port is yours to forward) |
| C22 | The clock. **Built 29 December 2026** | M | C18 |
| C23 | The cinema's page. **Built 29 December 2026**; the phones and Safari are left to try, with you | L | C19, C20, C22 |
| C24 | Fritz's side of the cinema, and Settings | M | C2; C21; C23 |
| C25 | The cinema made safe, and one real evening | M | C24 |

C1 and C2 can be tried by hand against the server C0 leaves, before C3's pages exist. C5's usher needs nothing of Plex but a title, and C6 needs nothing built at all. The slices are numbered as they were written, not as they would be built: after stage 1 the order is C17, then C18 to C25, with C7 to C9 and C16 left unbuilt unless the cinema falls through, and C10 to C15 last.

## Considered and not taken

1. **Starting Watch Together rooms for you through `together.plex.tv`.** It would put a room in each invited person's Plex app, as the Mazi bot did. It is undocumented, one call it leans on was withdrawn in 2026, its relay is reported to check no token, Plex's terms forbid finding such things out, and your friends have no Plex accounts.
2. **A bot that plays the film into a voice channel.** Bots can't send video, and the programs that do run on a user's account, against Discord's rules.
3. **SyncLounge.** Barely kept alive, and every viewer needs Plex all the same.
4. **Running one of the young rooms-in-front-of-Plex projects.** Each opens this PC to the internet with code that, by its own word, nobody has audited. They are worth reading before C18, C10 and C16.
5. **Jellyfin or Emby beside Plex, with a guest-link front end.** A second media server to keep, a door to this PC, and one conversion for each viewer. You asked for Plex.
6. **Carrying Plex's installer, or ffmpeg, in Fritz's.** Plex's terms forbid the first, and a carried copy of either would age.
7. **Inviting people to your library by program.** Your answer, and the call isn't documented.
8. **Plex as a Windows service,** so it runs when nobody is signed in. Only by other people's wrappers, which break Plex's own updater.
9. **Letting the model read descriptions.** They are other people's words from the internet.
10. **Verifying the Activity with Discord.** It would force Public Bot on.
11. **python-plexapi as a dependency.** See C1.
12. **Cloudflare's free tunnel for the film.** Against its terms.
13. **Plex's own converter as the maker of the copy.** It works as a film plays, not beforehand. Its download queue converts once, but downloads are a Plex Pass function made for Plex's own apps. Plex's converter serving a room as the film plays is another matter: C16.
14. **A rented browser in the cloud** (Hyperbeam, WatchParty's own). The film still has to be served to it, and it costs by the minute.
15. **A page of ours that redirects to `plex://`,** to open the Plex app from Discord. It needs a public page, and no such form opened a title on an iPhone.
16. **A rented server that passes pieces on from this PC as they are asked for.** More programs at both ends, the laptop awake and the line carrying the film as it plays. Sending the copy beforehand does the job with the tools Windows carries. That holds for a copy. The straight road (C16) has no copy to send, so there the rented server does pass requests on.
17. **Running the room's site ourselves** on the rented server. It can be done, and it is a whole service to keep.
18. **Plex's own address in the room.** It carries a key to the whole server, names your home's address, and leaves nobody to keep the conversion alive. See [Straight from Plex, with no copy](#straight-from-plex-with-no-copy).
19. **The cinema as a part of the brain.** Less to start and stop. But a hole in the page's server would then sit beside his keys and his memory, and a restart of his would stop the film.
20. **Plex's converter as the cinema's source.** It makes the picture anew, which is the thing to avoid here. It wants a pass for the graphics card's help, and it would put Plex's key within the cinema's reach. The file is played instead.
21. **An app your friends install,** which could play all that is in a file, a disc's own sound included. You asked for a link, and Plex's own apps already are that app.
22. **A sign-in of the cinema's own,** with passwords, or codes he sends. Discord knows who your friends are already, and a password is one more thing to lose.
23. **Your browser sending the film,** as the room sites offer. The picture is made anew at about 5 Mbps, which is the limit this stage is there to lift.
24. **Letting in only your friends' internet addresses.** The door can't know a friend's address before they come to it, Discord tells no bot anybody's address, and a phone's changes as it moves.
25. **A certificate on each friend's device,** so that the door refuses a stranger before any page is asked for. It names a device and not a person, and putting one on a phone is more than a link asks.
26. **A private network app on every friend's device.** Nothing in your home would answer a stranger at all. Each friend installs it and joins your network, and you asked for a link.

## What this plan doesn't do

- Get films. He searches what is in your folders, and nothing here downloads, requests or records anything.
- Music, photos, live television.
- Plex accounts, shares or a Plex Home for other people.
- Remote Access for Plex's own apps. If you later give somebody a share, C4's status can grow a line for it; nothing here opens a port for Plex.
- Telegram and the web chat. `/watch` is Discord's and the desk's.

## Risks, ranked

1. **Something of ours on the internet (C8, C16, the cinema).** It is the one part where a mistake costs more than a broken feature. An address that lives one evening and serves one film bounds it. It is never the brain's own port, and with the rented server nothing reaches into this PC at all. The straight road (C16) is the same risk with this PC serving: only a film's pieces pass, under an address that dies with the evening, and Plex's key never leaves this PC. The cinema is the largest of these: a program of ours that answers the internet for an evening. What bounds it: it holds none of his keys, it hands one film's pieces to people Discord vouched for, its door is open only while an evening is, and somebody who didn't write it reads it before any friend is let in (C25). With the forwarded port you chose, this PC itself answers the internet on those evenings, and your friends' devices learn your home's address. A well-kept web server stands between the internet and the cinema, and between evenings the port leads to nothing. The door answers nobody without that evening's link, and the two programs behind it are boxed in as far as Windows allows. What stays is that the web server reads every knock before it turns it away.
2. **The rules.** A film's own licence, whatever the tool. Yours to decide, before C6's evening.
3. **The untouched picture doesn't play for some friends.** Browsers and devices differ, above all with HEVC and HDR. C17 finds out on your own devices, each film's card says what it will offer, and the made 1080p is there for the rest. Nobody is left out, but not everybody gets the original.
4. **Your line.** At 460 Mbps it carries ten at the original for all but a 4K disc's own picture. From the laptop over Wi-Fi C17 measured 348: ten up to a width of 27 Mbps, fewer above it. And each friend's own line has to take the film as well.
5. **A link is open to whoever holds it.** It goes into a private thread with the named, and dies with the evening. Only a room of our own checks who is pressing (stages 3 and 4).
6. **Somebody else's site.** WatchParty's room-making call isn't promised to other programs, and any site can change. Two sites behind one shape, and the shared screen as the fallback.
7. **Plex changes under us.** It changed its prices, its apps and its sign-in in two years. Stage 1 uses only the published API, and the title's links are the borrowed forms: if they stop opening, the card says "look for it in Plex" instead.
8. **The claim can't be done by a program.** C0 found so: it costs you a sign-in on a page of Plex's, which the server opens by itself. The quiet install works.
9. **The laptop.** Asleep or shut, there is no film, except in a room at a link whose copy already lies on the rented server. He says so. A film night is a reason for *keep awake*.
10. **The graphics card is shared.** C17 measured it: he answers nearly as fast. In one of the card's slow spells both crawl, and a film made ready beforehand avoids that.
11. **Your library's titles are seen** by those you name, and by whoever reads the channel a card lands in.
12. **Titles as text.** A file's name becomes a title he reads. They are kept short and handed to the model as quoted data, as item names from Guild Wars 2 are.
13. **Pings that annoy.** He pings once, the named only, and only when you pressed a button that evening.

## Questions still open, with the defaults I'd take

1. **C0 downloads Plex's installer (96 MB) and installs it here.** Answered: yes, on 28 December 2026, and done.
2. **Films only, or shows too?** Default: both, a library each.
3. **`/watch` for YouTube as well (plan 28's F40)?** Default: yes, the one command.
4. **The newer Plex sign-in or the older?** Settled by C0: the newer. His packages sign it.
5. **A Plex Pass, and when.** Default: not for stage 1. C3 shows what it would add once the server runs.
6. **Which room for your friends.** Default: the usher first, then the cinema, if its trial (C17) passes. C6's evening by hand once, for nothing. Stage 2's built slices only if the cinema falls through.
7. **WatchParty Plus, $5 a month,** if your browser sends the film to more than about five. Default: only after C6 shows the free kind falling short.
8. **The door for a copy (C8).** Default, if C6 chooses a copy: a small rented server that holds it for the evening, with a name of its own. Renting it is yours, so it waits for your word.
9. **The room inside Discord (stage 4) at all.** Default: decided after the cinema has been used for a few evenings. Its trial (C10) waits for your word: it switches Activities on for his application.
10. **A small server kept for film nights,** if Discord's gate doesn't open in the larger one. Default: yes, rather than giving the room up.
11. **A copy first, or straight from Plex (C16)?** Default: neither, while the cinema is on the road. Should it fall through: the copy first. C0's trial of the straight road passed for one film, and it is built after C9 only if you want it. It wants your Plex Pass.
12. **What the laptop itself sends.** Your line sends 460 Mbps, by your word on 28 December. C17 measured 348 from the laptop over Wi-Fi, for a minute. Default: a cable for the evenings with a disc's own picture.
13. **C17 fetches ffmpeg,** as C7 would have. Answered: yes, on 28 December 2026, for the trial. C19 brings it into Settings at your click.
14. **The name for your home's address (C21).** The door itself is settled: a forwarded port, your choice on 28 December. Answered for the name on 29 December: a free one, from Duck DNS. One of your own does as well.
15. **Whose name the sign-in shows.** Default: Fritz's own application, with one address added to it in the Developer Portal, which is yours to do.
16. **Who holds play and pause at the cinema.** Default: you, and whoever you name host for the evening.
17. **C21 fetches Caddy,** and has you forward port 443 on your router. Answered: yes to Caddy on 29 December 2026, for the trial. The port is yours to forward, once you want to try the door.
18. **How a named person gets through the door.** Default: Discord's sign-in on the cinema's page, which a link passed on can't get around. A link made for one person, from a button of his, only if C17 shows the sign-in failing on phones.
19. **Your own Fritz and the cinema (C24).** You run him by hand, beside a desk app built without a brain, and the cinema is run only beside a brain the desk app runs. Default: the desk app hands him the word over the line they have already, and finds the cinema in his folder. Settled in the building on 30 December 2026: the word goes over that line, and the desk app runs a cinema of its own, for the reasons given at C24.

## Decisions to record (proposed for `DECISIONS.md`, after plan 28's 79 to 86)

- **87.** Fritz never carries or mirrors Plex, nor a converter. Setup fetches each from its maker, at the owner's click, at the version named that day.
- **88.** He uses Plex's published API and nothing else of Plex's: no rooms service, no invitations, no call found by taking something apart.
- **89.** What a library's descriptions say never reaches the model. Cards are placed by code.
- **90.** People may ask what is in the library only in a server the owner switched on, and only if named there, unless the owner set that server to everyone.
- **91.** A room's link goes only to the people the owner named, in a private thread. A copy's address lives one evening and serves that one film.
- **92.** A copy is made before the evening, at the owner's word, never during it. Plex converts while a film plays only on the straight road, which the owner chooses for that evening. The cinema cuts a film when the owner opens it, beforehand or as it starts.
- **93.** He pings for a film only when the owner pressed for it that evening, once, and only the named.
- **94.** An Activity of his stays unverified and private.
- **95.** The room hands a piece of film only to a person the owner named, whom Discord says is in that room at that moment.
- **96.** A copy is made from the owner's own file, which Plex names. Plex's own address and its key are never handed to a room, a site or a person. Where Plex's stream serves a room, it passes through him.
- **97.** Nothing of Fritz's runs on a rented server. His keys there do two things and nothing else: put files into one folder and take them out, and hold a line open from this PC.
- **98.** The straight road is built only with the owner's Plex Pass in place. It passes on nothing of Plex's but a film's pieces.
- **99.** The cinema is a program of its own. It imports nothing of the brain's, and holds none of his keys, none of Plex's and no secret of Discord's. With a rented server in front, its one key would hold its own line open and do nothing else.
- **100.** Where a guest's device can play the picture in the owner's file, the cinema sends that picture untouched. A picture is made anew only for a device or a line that can't take it.
- **101.** The cinema hands a piece of film only to a person the owner named for that evening, whom Discord's sign-in vouched for. It asks Discord who they are and nothing more, and keeps nothing of Discord's.
- **102.** The cinema answers the internet only while an evening is open, and only with its page, the sign-in, the clock and that evening's film.
- **103.** The cinema plays only a file that Fritz named from inside one of Plex's library folders. A guest can name no file.
- **104.** The cinema's door is one forwarded port, by the owner's choice on 28 December 2026. It leads to a web server on this PC that is fetched from its makers, never carried, and that runs only while an evening is open. A rented server in front stays written as the other door.
- **105.** The cinema's door answers only a request that carries that evening's word, and closes on any other without an answer. The programs behind the forwarded port are given as little of this PC as Windows allows: that evening's folder and their own settings. Neither ever asks the router to open anything.

## Sources (read 27 and 28 December 2026)

Plex:
- Watch Together returns: <https://forums.plex.tv/t/watch-together-is-back-what-else-did-we-ship-in-2026/947326> (15 December 2026)
- Watch Together's questions and answers: <https://support.plex.tv/articles/frequently-asked-questions-watch-together/> (25 February 2025)
- A Plex employee on rooms and requests: <https://forums.plex.tv/t/947376/8> (16 December 2026); the request for a link or a code, closed: <https://forums.plex.tv/t/789994> (2022)
- Plexamp 5 and its rooms with a link: <https://forums.plex.tv/t/947816> (25 December 2026)
- The links that open Plex's phone apps: <https://watch.plex.tv/.well-known/apple-app-site-association>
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
- Who is in an Activity, and the proxy's signature: <https://docs.discord.com/developers/activities/development-guides/multiplayer-experience>; phones: <https://docs.discord.com/developers/activities/development-guides/mobile>; the *Launch* command: <https://docs.discord.com/developers/interactions/application-commands>, <https://docs.discord.com/developers/activities/development-guides/user-actions>; the kit: <https://docs.discord.com/developers/developer-tools/embedded-app-sdk>
- A button that opens the app's own Activity: <https://docs.discord.com/developers/interactions/receiving-and-responding>; buttons' links: <https://docs.discord.com/developers/components/reference>; an event's location: <https://docs.discord.com/developers/resources/guild-scheduled-event>
- Discord's sign-in for an application: <https://docs.discord.com/developers/topics/oauth2>
- Sharing a screen: <https://support.discord.com/hc/en-us/articles/360040816151>; Nitro's prices: <https://discord.com/nitro>
- Community guidelines, rule 14: <https://discord.com/guidelines>; copyright: <https://discord.com/safety/copyright-trademark-policy-explainer>
- discord.py's `launch_activity` and voice states: <https://discordpy.readthedocs.io/en/stable/interactions/api.html>, <https://discordpy.readthedocs.io/en/stable/api.html>

Rooms:
- WatchParty: <https://github.com/howardchung/watchparty> (its README, `server/discordBot.ts`, `server/server.ts`, `server/room.ts`, `src/utils/utils.ts`, `src/components/App/App.tsx`, and `FileShareModal.tsx`, `SubscribeModal.tsx` and `SubtitleModal.tsx` under `src/components/Modal/`)
- Watch2Gether's API: <https://community.w2g.tv/t/watch2gether-api-documentation/133767>
- OpenTogetherTube: <https://github.com/dyc3/opentogethertube>
- emby-watchparty: <https://github.com/Oratorian/emby-watchparty>; Kosmi: <https://kosmi.io/>; Hyperbeam: <https://hyperbeam.com/>

The copy and its door:
- Cloudflare on video: <https://www.cloudflare.com/service-specific-terms-application-services/> (14 December 2026), <https://developers.cloudflare.com/fundamentals/reference/policies-compliances/delivering-videos-with-cloudflare/>; R2's prices: <https://developers.cloudflare.com/r2/pricing/>
- Tailscale Funnel: <https://tailscale.com/kb/1223/funnel>
- ffmpeg's builds for Windows: <https://ffmpeg.org/download.html>
- What the player of a film in pieces asks of the server: <https://github.com/video-dev/hls.js>
- Caddy's certificates, and its asking another server about a request: <https://caddyserver.com/docs/automatic-https>, <https://caddyserver.com/docs/caddyfile/directives/forward_auth>; installing it: <https://caddyserver.com/docs/install>; closing a connection unanswered, what a request can be matched by, and its options: <https://caddyserver.com/docs/caddyfile/directives/abort>, <https://caddyserver.com/docs/caddyfile/matchers>, <https://caddyserver.com/docs/caddyfile/options>
- Jellyfin's streams and conversions: <https://github.com/jellyfin/jellyfin>

The cinema:
- Which browsers play HEVC, and Dolby's sound: <https://caniuse.com/hevc>, <https://caniuse.com/ac3-ec3> (read as its data files, `features-json/hevc.json` and `features-json/ac3-ec3.json` in <https://github.com/Fyrd/caniuse>)
- What the player passes on untouched, and what it plays: hls.js's README, at the address above
- ffmpeg's output for films in pieces: <https://ffmpeg.org/ffmpeg-formats.html>
- A key that may only listen on one port: <https://man.openbsd.org/sshd.8>
- nginx keeping what it passes on, and asking about a request: <https://nginx.org/en/docs/http/ngx_http_proxy_module.html>, <https://nginx.org/en/docs/http/ngx_http_auth_request_module.html>
- Rented servers' disks and traffic: <https://www.digitalocean.com/pricing/droplets>, <https://docs.hetzner.com/cloud/billing/faq/>
- How wide films are: <https://en.wikipedia.org/wiki/Blu-ray>, <https://en.wikipedia.org/wiki/Ultra_HD_Blu-ray>, <https://help.netflix.com/en/node/306>

Others:
- python-plexapi: <https://github.com/pushingkarmaorg/python-plexapi>; its open request for Watch Together: <https://github.com/pkkid/python-plexapi/issues/502>
- The rooms service, as others found it: <https://gist.github.com/JonnyWong16/ad81a420e8f1f87fc0622d935520e410>; <https://github.com/pannal/plex-for-kodi/pull/300>; the Mazi bot: <https://github.com/Wamy-Dev/Mazi>
- SyncLounge: <https://github.com/synclounge/synclounge>
- Rooms in front of Plex: <https://github.com/playdarr/Playdarr> (its README, `src/routes/stream.js` and `src/providers/plex.js`), <https://github.com/jcll/movie-night>, <https://github.com/radbot44/uburoom>, <https://github.com/MonkeyGoneWIld/plex-discord-theater>
- A stream address for outside players: <https://python-plexapi.readthedocs.io/en/latest/modules/base.html>
- How the server answers other sites: <https://www.tenable.com/security/research/tra-2020-35> (15 June 2020)
- The server's names under `plex.direct`: <https://words.filippo.io/how-plex-is-doing-https-for-all-its-users/> (6 June 2015)
- The quiet install's switches: <https://silentinstallhq.com/plex-media-server-silent-install-how-to-guide/> (12 October 2025)

Not read, and said so above: anything that needs a running Plex, and your line's speed. Plex's help pages refuse some automated reads; the two this plan rests on most (Watch Together's, and remote playback's) I read in a browser in the first round, and the site refused every read in the second.
