# Mister Fritz

Mister Fritz is an AI assistant for your own PC, with the manner of a sardonic English butler. The models he thinks with run there too, in [Ollama](https://ollama.com). He stands on your Windows desktop as a figure you can type or talk to, answers on Discord as a bot of your own, and has a chat page for your browser; he can be on Telegram as well. He remembers what you tell him, searches the web, reads your documents, sets reminders, looks at pictures and can make them, and speaks.

This repository holds both sides of him: the brain, in Python with LangChain and LangGraph, and the desktop app, in [`desktop/`](desktop/README.md).

---

## Install

**On a Windows PC, with the installer.** Download the newest `Mister-Fritz_…_x64-setup.exe` from [Releases](https://github.com/NickSanft/MisterFritz/releases) and run it. It installs both sides of him, for you alone and with no administrator: the figure on your desktop, and the brain behind him, with a Python of its own. His first run then asks for the rest, a step at a time: [Ollama](https://ollama.com/download/windows) and the models he thinks with, a Discord bot's token if you want him on your server, your settings, a Guild Wars 2 key if you play, how he looks, and the keys that call him. Any of it can wait: it is all in his settings afterwards.

**To ask him something,** press Ctrl+Alt+F, or double-click him. A right-click brings his menu.

- **What it takes:** 64-bit Windows 11 (he hasn't been tried on 10), about 1.5 GB free while he installs and half that once he has, and about 3 to 20 GB for his models, which setup fetches when you say so. [System Requirements](#system-requirements) has what each asks of the graphics card.
- **Windows will warn you.** The installer isn't signed, so SmartScreen says *Windows protected your PC*: choose *More info*, then *Run anyway*. Where Smart App Control is on, Windows blocks it: [desktop/README.md](desktop/README.md#installing) has the choices.
- **To check the file,** hold what `Get-FileHash` says of it to `SHA256SUMS.txt`, beside it in the release. With the [GitHub CLI](https://cli.github.com), `gh attestation verify <the file> --repo NickSanft/MisterFritz` says whether this repository built it.
- **What he does without, installed:** making pictures (`/gen`) and reading scanned PDFs. What those need is too big for an installer, or under a licence that asks more. Run him from this repository for them, and to have him on Telegram.
- **He hears you once you say so.** Settings › Voice offers *Let him hear you*: about 535 MB, fetched once and checked. Then he hears push-to-talk, and voice messages on Discord. Until then, type to him.
- **He speaks once you have fetched his voice.** The same page has it, about 122 MB: he then speaks at your desk, and on Discord with `/voice`.
- **He can read your Gmail, your calendar and your Drive,** and change nothing there, once you have set that up in Settings › Google. With [a Google account of his own](#letting-him-suggest-on-your-docs) he puts suggestions on a Google Doc that you share with him, when you ask, for you to accept or refuse. It takes about a quarter of an hour, and [this](#google-read-only-yours-alone) says what he may see and where it goes. Give him the link of a Google Doc, and he proofreads it and checks its facts.
- **If you ran him from this repository before,** Settings › Documents & data's *Bring over what he knows* copies it all from that folder: his memories, his conversations, his documents, his settings and his place on Discord. Nothing there is changed. Don't run both after that.
- **He updates himself, when you say so.** Once a day he asks GitHub whether there is a newer version, which Settings › About can turn off. *Update* there fetches it and checks it while he carries on, and lists what is new in it; it goes in when you press *Restart now*, or as you quit him. The tray's menu says when there is one. Version 0.6.0 can't yet: run the next installer over it.
- **What he remembers stays on your PC,** in `%LOCALAPPDATA%\com.divora.fritz\brain`. Upgrading and uninstalling leave it there, unless you tick *Delete the application data*, which takes all of it.

**Anywhere else, or to work on him,** run him from this repository: [Prerequisites](#prerequisites) and [Installation](#installation), below.

---

## Features

| Feature | Details |
|---|---|
| Conversational AI | Witty butler-like responses via local Ollama LLMs |
| Per-user Memory | What you tell him of yourself, and summaries of your conversations, kept apart for each person in ChromaDB and found again when they bear on what you say |
| Document RAG | Questions of your own documents (Word, PDF, Excel, CSV, text and Markdown) with `/lore`, or by asking: yours alone, unless you share them |
| Web Integration | Live web search ([who gets the words](#web-search)), and he reads the page at an address: pages of the public web alone, never one on his own PC or a home network, whoever asks |
| Image Generation | Text-to-image via Stable Diffusion XL (GPU-accelerated, long-prompt capable) |
| Voice Synthesis | Speaks on Discord as he can at your desk (Kokoro, on the processor), or with Coqui XTTS v2: in a voice channel, or as a voice message, with which he answers a voice note too |
| Vision Analysis | Looks at the images you attach, with Gemma 4 itself (LLaVA where he thinks with another model) |
| File Operations | Sandboxed file read/write/edit/search in a workspace of your own (`/workspace enable`); running programs is for admins only |
| Scheduled tasks | Recurring prompts and one-shot reminders via `/schedule`, delivered in the channel they were set in (one set on a private `/ask`, in your direct messages), and to your desktop app when it is connected; and reminders asked for at the desktop app, which show there and need no Discord |
| Discord's own polls and events | Ask him in a server for a poll, and he puts one up; ask for an event, and he shows you one for the server's calendar, made once you press *Make it* |
| Direct-message relay | `/tell message` carries your exact words to another member by DM, attributed to you; they can reply through Fritz, or refuse with `/relay block`. On by default — see [Direct-message relay](#direct-message-relay) |
| Guild Wars 2 | Opt in with your own API key, in a private form (`/gw2 register`, or the desk's Settings › About you) or on the host. Off by default — see [Guild Wars 2 accounts](#guild-wars-2-accounts) |
| Films in your Plex library | He finds one for you, and on Discord for those you name, and puts up its card with `/watch`; for a [film night](#a-film-night) he makes the event, and calls people once you share your screen. Off by default — see [Plex](#fritz-and-your-plex-server) |
| Desktop companion | Fritz as a figure on your Windows desktop, asked from a prompt and answering in a bubble, talking to this brain over `/companion` — see [Desktop companion](#desktop-companion) |
| Web chat | A chat page in your browser at `http://127.0.0.1:8001/chat`, behind a password of its own, with no Discord needed ([Chat UI](#chat-ui)) |
| Admin panel | Pages for you alone at `http://127.0.0.1:8001/`: what he keeps of each person, the schedules, the documents and how he is doing ([Admin panel](#admin-panel)) |
| Google, read-only | He reads your Gmail, Drive and Google Calendar when you ask, on your own conversations and nobody else's, and goes through a whole Google Doc as a proofreader would; with a Google account of his own, he puts what he found on a doc you share with him, as suggestions. Off by default ([Google](#google-read-only-yours-alone)) |
| Telegram | `main_telegram.py` answers typed and voice messages there, with the same brain. Opt-in, from this repository |
| Cards and dice | Built-in deck system with success/failure mechanics for tabletop-style play, and dice, by `/roll` or when asked |
| Observability | Prometheus metrics on `:8000/metrics`, health on `:8000/health`, and Prometheus and Grafana beside him in Docker Compose |
| Canary deployment | Argo Rollouts canary steps with Prometheus-based promotion gates |
| Local DevOps sim | Canary rollout simulation via Docker Compose — weighted routing, Prometheus gates, auto-rollback, against a mock service rather than the real image |

---

## Discord Slash Commands

| Command | Description |
|---|---|
| `/ask <prompt>` | Ask him anything, wherever you are: only you see the answer, unless you turn `private` off. `file` takes a picture, a recording or a small text file |
| `/hello` | Greet the bot |
| `/lore <query>` | Search the documents in `input/`: yours alone, unless you share them (`DOCUMENTS_SHARED`). The answer says which file and page it is from, and a button beneath it shows you the passage |
| `/gen <prompt>` | Generate an image from a text description. A plainly adult one he declines |
| `/voice <message>` | He answers aloud: in the voice channel you are in, which he joins for it, or else in a voice message |
| `/join` / `/leave` | Join the voice channel you are in, or leave it. When he can't, he says why. While he is there, what you ask him in that channel's own chat, by a mention or a reply, he answers aloud in the channel as well. He leaves by himself once only bots are left there, or after five minutes with nothing to say (ten seconds, where he came for `/voice` alone) |
| `/roll [dice]` | Roll dice, written as at any table: `1d20+7 adv; 1d8+4 slashing`, `4d6kh3` (keep the three highest), `4d6dl1` (drop the lowest), `2d6ro1` (a 1 is thrown once more; `rr1`, until it is none), `3d6!` (a 6 brings another), `6d10>=8` (count those of 8 or more), `4dF`. Every die is shown, those that don't count struck through. *Again* adds a line and writes over none |
| `/draw <num_cards>` | Draw cards from a deck of your own (1–40), laid out in one picture and counted by the rules of the house. *Draw one more* adds to the same hand, and *Reshuffle* begins a new deck. The deck keeps its order until you have drawn all of it, for 40 days after the last draw, whether or not he was restarted meanwhile |
| `/cards_remaining` | Check how many cards remain |
| `/reload_deck` | Reset your deck |
| `/lock` | The day's puzzle, the same for everybody: four of his seven sigils, each once, in the right order, in seven tries. Only you see your tries; *Show the room* says on which you opened it, and nothing of how |
| `/oracle` | His 22 old cards, each drawn for him: one for your day, the same until midnight; three, or five laid as a table with a covered dish, once you have asked them something in a form. What each means is written there. *Read them for me* has him say what he makes of them, aloud too if you sit in a voice channel. Everybody sees the cards unless you say `private`. Your question he shows to nobody else, and neither it nor the cards are kept |
| `/whoisfritz [minutes]` | A game for a server's channel, *Which of you is Fritz?*: he asks something, everybody answers in private, and his own answer is put among theirs. All are shown at once and written alike, and you press the one you take for his. For two to fourteen of you, with five minutes for each half unless you say |
| `/initiative` | The order of turns in a fight, in one message: *Join* takes a roll or a bonus (`+3`), and *Next turn* moves on. Whoever is in it can press those. Used again, it brings the order down to the end of the channel. It is put away 12 hours after the last press |
| `/watch <title or link>` | He finds a film or a show in your [Plex library](#fritz-and-your-plex-server) and puts up its card: the poster, the year, how long it is, what it is about, and where to open it. Titles are offered as you type. For you anywhere, and in a server for those you let in. Or give it the link of a YouTube video, which anybody may: he puts it up ready to copy, with a button that opens Discord's own *Watch Together*, where you paste it. There only while `PLEX_ENABLED` is on |
| `/plex here [who]` / `stop` / `who` | (Yours alone) Let people in this server ask him for films: those you name, or everybody. `who` shows how it stands |
| `/plex allow <member>` / `remove <member>` | (Yours alone) Name somebody who may ask in this server, or take them off the list |
| `/plex libraries` | (Yours alone) Tick which of your Plex libraries he may show. He shows none until then |
| `/almanac here [what]` / `stop` | (Whoever manages the server) One post he keeps in that channel, each in place of the last: [the week ahead, or tonight in Tyria](#the-almanac) |
| `/health` | How he is, in plain words: whether his mind is there, his voice, whether he paints, and your reminders. *The figures* has the metrics, and whether he would be heard in a voice channel *(ephemeral — only you see it)* |
| `/help` | What people ask of him, and a menu of topics with every command that is yours to use (Guild Wars 2's once you have registered a key). Press one to have it put in your message box |
| `/about` | His version, his models, where your data is, and ArenaNet's notice |
| `/workspace enable` | Create a sandboxed workspace and turn on file tools for yourself. Where on the PC it is, admins alone are told |
| `/workspace disable` / `status` | Manage your workspace |
| `/workspace set <path>` | (Admin only) Register an arbitrary host path as your workspace |
| `/forget memories` / `conversation` / `schedules` / `all` | Delete stored data Fritz has about you |
| `/export` | Download a JSON snapshot of everything Fritz has stored about you |
| `/schedule add <every> <prompt>` | Schedule a recurring prompt in this channel: choose `every` from a few offered (every morning at 9, weekdays at 8…), or type an interval or a cron. `description` gives it a name in your list, and `ping` has it mention you each time ([Scheduling](#scheduling)) |
| `/schedule list` / `remove` | See your schedules, and when each next runs where you are, with a button beside each that cancels it; or choose one to cancel |
| `/schedule list_all` | (Admin only) Schedules across all users |
| `/tell message <recipient> <message>` | Carry your exact words to that member of the server by DM, attributed to you. On unless `RELAY_ENABLED=false`. Or right-click the person, and choose **Apps → Tell through Fritz** |
| `/relay block <who>` / `block-everyone` | Refuse messages relayed to you, from one person or from everyone. `who` offers those who have sent you one; for anybody else, paste their user ID |
| `/relay unblock <who>` / `status` / `forget-blocks` | Manage whom you are refusing: `status` lists them, with an *Unblock* button beside each |
| `/gw2 register` / `status` / `forget` | Give Fritz your Guild Wars 2 API key in a form only you see, see what he holds, or delete it. Only while `GW2_ENABLED` is on |
| `/gw2 account` / `characters` / `equip` / `masteries` / `vault` / `today` / `unlocks` / `wallet` / `find` / `price` / `exchange` | Look up your own Guild Wars 2 account, or the Trading Post, once you have registered a key. Only you see the answer unless you choose `share`, or press *Show everyone* beneath it within ten minutes. `equip` with no name offers your characters beneath the list, to look at one |
| `/gw2 tradingpost` | Your own Trading Post: open buy orders or sell listings, what you bought or sold in the last 90 days (or fewer `days`), or the delivery box. Only ever shown to you, `share` or not |
| `/gw2 achievements` | Your Guild Wars 2 achievements: one by name, and a collection's steps still to do; a category or group of the achievement panel; the nearest to done; or, with nothing given, your achievement points |
| `/gw2 legendary` / `goal set` / `goal clear` | How far you are from a legendary, or a legendary armor set: what you hold toward it, what is still to make and to get, roughly its cost, and the collections on the way. `goal set` keeps one in mind, which `/gw2 legendary` with no name answers for |
| `/whereintyria [minutes]` | A game for a server's channel, *Where in Tyria?*: a painted piece of the map, a place ringed in it, and four zones. *A hint* names the place, to you alone. For anybody there, with no key; three minutes, unless you say. Only while `GW2_ENABLED` is on |

Direct messages and `@mentions` trigger the full agent with all tools; so does `/ask`, but for polls, server events and, where [his relay tool](#direct-message-relay) is on, messages carried to others: those take a message. In a server Discord offers you two of him, himself and the role it gave him there: pick himself. Of a message that mentions only the role Discord doesn't show him the words, so he asks you to say it again to him. `@everyone` and `@here` don't call him. In a server he answers a message as a reply to it. Nothing he writes pings anyone, whoever it names, but a reminder, which mentions the person it is for ([Scheduling](#scheduling)), and in a server his answer to a message, if it took him more than half a minute: that one comes as a new reply that pings you, and the message he was thinking in goes (one he was told to stop stays where it is, and pings nobody). In a channel where his role may not *Read Message History* he can't reply, so his answers there are ordinary messages and ping nobody.
Attach images, recordings, Discord voice messages or small text files, and he takes them in with what you type. He looks at the images before he answers, whether or not you say anything of them (the first four of a message; ask in it about the rest, or send them again), and says so when he can't. By the next message he no longer has them, unless you reply to the one they are in. Once he has [a voice](#voice-and-transcription), a voice message is answered in writing and then with one of his own (or aloud, in the chat of the voice channel he stays in). Of a text file he reads up to 100 KB, and as much of its beginning as he can keep in mind (24,000 characters, all the files of one message together, and fewer of figures, a log or JSON, which take more of his room: some 9,000 of figures alone). Ask about it in the message it comes with: once the conversation outgrows what he keeps in mind, he has only the beginning and the end of a long one before him, and his answer about it. A sticker he knows by its name, and a poll by its question and answers, with the votes if Discord sends them along. What he can't open, or is over his limits (`DISCORD_FILE_MAX_MB`, `DISCORD_RECORDING_MAX_MIN`), he says, beneath his answer or instead of one; of a PDF, a Word file or a spreadsheet he tells his owner that he reads it from the documents folder (`DOC_FOLDER`).

With `/ask` you ask him in a channel without anybody else there seeing it, or his answer: what you asked stands above it. With `private` off, everybody there sees both. The answer comes where he was thinking and pings nobody, even if it took him minutes. One that only you see is gone once you start Discord anew; in a direct message with him it stays in the chat. What is said there belongs to the same conversation as the rest of what you say to him, as a direct message does ([Identity](#identity)). A reminder you ask for on a private one comes to you as a direct message, not in the channel, and so does one from a channel he may not write in. Discord takes no answer to a command after fifteen minutes, so one that takes him longer comes as a direct message too. For both, your direct messages have to be open to him. He carries no messages from `/ask`: that is `/tell`.

Reply to a message, and he reads that one too, with its pictures, recordings and text files: ask "what does this mean?" of it. One of your own conversation with him, his to you or yours to him, only shows him what you mean. Any other, an answer he gave somebody else too, he treats as a forwarded message (below). In a server the words of another's message may not reach him, as Discord keeps back those of one that doesn't mention him; then he says so beneath his answer, and you can ask him the other way:

To ask him about a message, whoever wrote it, right-click it, or on a phone press and hold it, and choose **Apps → Ask Fritz about this**. A form opens that shows how the message begins, with room for a question; leave it empty, and he says what the message is. He reads that one message, with its pictures, recordings and text files, and none around it. In a channel only you see his answer, which comes as one to a private `/ask` does. Nobody is told that you asked. What he reads there is treated as a forwarded message is (next).

In a direct message you can forward him something: he reads it, its pictures and its recordings, as somebody else's words and not yours. What you write in Discord's Forward window is answered with it. On such a turn he has no tool that carries a message to anyone, none for your workspace, and doesn't look into your mail, files or diary, since a message can be written to steer him. Nothing of that turn goes into what he remembers of you, and the message isn't kept with the conversation, only his answer: to ask about it later, reply to it, or forward it again.

In a server, ask him for a poll ("a poll, please: Friday or Saturday, for two days") and he puts up one of Discord's own in the channel, as a reply to you: a question of up to 300 characters, two to ten answers of up to 55 each, for one hour to 32 days (a day, unless you say), with one choice each or several. Discord counts the votes, shows who gave them, closes it and says how it went. He keeps one open at a time in a channel, and can be asked how it stands until a week after it has closed. It can't be changed, but whoever asked for it, anybody who may manage messages there and his admins can have him close it or take it away; delete the message that asked for it, and only the last two can. A poll that is taken away takes its votes along, so he does that on no message that has him read somebody else's words as well, as a reply to them does: say it in one of its own, or reply to the poll. His role needs *Create Polls* and *Read Message History* there, and he puts up none for somebody who may not make polls there themself. He makes none on a turn on which he has read the web or your mail, files or diary, as those could choose its words: ask for it in your next message. Nor does he in a direct message, or for `/ask`, `/voice` or a schedule.

Ask him there for an event ("put the raid on the calendar, Friday at 8 pm, in the Bridge") and he shows you one for the server's own calendar: what it is, when, where, and until when. Over it is a picture of his: a curtain held back from his circle, and in it the moon as it is that night, which the event then has as its cover. It is made once you press **Make it**, just as it stands there, and nobody else can press that; tell him what is wrong with it, and he shows you another. Where it is can be one of the server's voice channels, by its name, or any place in up to 100 characters. Unless you say, it is *Here on Discord*, or in the voice channel whose chat you ask in. One in a voice channel begins once you press **Start it** beneath it, which Discord doesn't do by itself, and drops one that never began some hours after its time; it ends once everybody has left, whatever end it has on the calendar. Any other begins at its time, and ends two hours later, unless you say. You give the time by his clock (`SCHEDULE_TIMEZONE`), and Discord shows it to each of you by your own. **Call it off**, beneath it too, is for you, whoever may manage the server's events and his admins, as *Start it* is; to change it, call it off and ask for another. His role needs *Create Events* and *Embed Links*, and for a voice channel *View Channel* and *Connect* there; so do you, but for *Embed Links*. He makes none on a turn on which he has read your mail, files or diary, nor in a direct message, or for `/ask`, `/voice` or a schedule, and he doesn't know what else is on the calendar. For a reminder of your own, ask for a reminder.

While he works on an answer to a message, to `/ask` or about a message, there is a **Stop** button beneath it (on those last two for the first fourteen minutes), for whoever asked and for his admins. He stops at the next word and leaves what he had written; a model that is still being loaded, or a tool he is using, he finishes with first, but for a command, which is ended. Delete the message you asked with, or the one you forwarded with it, and he stops as well and takes his answer away. Either way the conversation keeps what was asked and what he had said by then, unless he hadn't begun on it.

If it is he who is stopped, or started again, every answer he is writing ends there, with what he had written and that he was called away: ask him again. Where he was killed before he could say so, he does it as he next connects, in any message that others can see; one of `/ask`'s that only you see stays as it was. What a schedule had begun on isn't posted that time.

His status says whether he can answer: *At your service*, *Attending to a request* while he answers somebody on Discord, *Waking up* while his models load, and *Indisposed* when Ollama can't be reached. Everybody who shares a server with him sees the same one, and it names nobody. On a full moon, a solstice or an equinox he has other words for being at your service, for the 24 hours round its exact moment: the same everywhere, so it doesn't tell anybody where he runs.

What he does and how it went have seals of his own there in place of stock emoji: a book while he consults the library, a square on *Stop*, a tick or a cross on what a command came to. As he first connects he puts these 27 up among his application's own emoji, where no server has to allow them, and he looks at each start whether one is missing or was drawn anew. Until one is there, the stock emoji it replaces stands. They are drawn by `art/build.py`, as his icons are, and are in `discord_art/`.

Some answers are cards of his: `/gw2 vault`, `today`, `wallet` and `legendary`, the last with a plate that shows which of a legendary's parts are in hand. The pictures on them are drawn on this PC as you ask, and what they show is in the words beside them too. Where Discord won't take a card, the same words come as a plain message. What stands under one can be pressed for ten minutes after it came, or after the last press.

His profile there can have a banner too: him, holding up the moon as it is that night. It goes up only when you say so, in the desktop app's Settings › Discord, where *See it* shows it first; the desk has to be [linked to you](#desktop-companion) if you run his brain yourself. From then on he puts up another whenever the moon has moved on an eighth of its way, about every four days. The banner he had before is kept in `fritz.db` and goes back up when you take his down. If you put one up yourself meanwhile, in Discord's developer portal, he leaves yours be and stops.

A relayed DM also carries **Apps → Block this sender** and `[Reply]` / `[Not now]` / `[Block sender]` buttons, so a recipient never has to learn a command to answer it or to stop it.

### The almanac

He says nothing in a server that nobody asked for, but for one post, where somebody who manages the server has asked for it with `/almanac here`. There is one in a server, in the channel it was asked for in. Each takes the last one's place and rings nowhere. In it is one of these:

- **The week ahead**, on Mondays: tonight's moon and when the next is full, a solstice or an equinox if there is one, and what is on the server's own calendar for seven days. An event in a voice channel that not everybody there may see is left out.
- **Tonight in Tyria**, every day: Guild Wars 2's fractals, raid bounties and dailies, as ArenaNet lists them for all to read, when each world boss comes, and *Count me in*, for who will be there. Nobody needs a key for it.
- **Both**, every day.

It comes at 00:12 UTC, some minutes after the game's own day begins, which in America is the evening before: so Monday's comes on Sunday evening there. If he was off at the time, it comes once he is back, and only the one. If he may not write there that evening, he tries again when the next is due, for four weeks. Each has *Stop* beneath it, for those who manage the server and whoever asked for it, and `/almanac stop` does the same. After eight weeks he asks whether it is to go on, and anybody there may say so; if nobody does, it ends a week later. No model writes any of it.

---

## System Requirements

Mister Fritz runs the LLMs locally via Ollama, so hardware is the dominant cost.

| Model | Approx VRAM | Approx RAM (CPU mode) | Notes |
|---|---|---|---|
| `gemma4-fritz` (Gemma 4 12B: thinking and fast model) | ~9.5 GB | ~12 GB | His model by default, for reasoning and for planning, summarisation and memory extraction both, with its thinking off. |
| `gpt-oss` (thinking model, the other choice) | ~12 GB | ~20 GB | Slower than Gemma 4, and chose the right tool less often when the two were compared. CPU inference is slow. |
| `llama3.2` (small model) | ~5.5 GB | ~6 GB | For a PC without a large graphics card, in both roles. CPU mode is comfortable. |
| `llava` (vision, for a thinking model that can't see) | ~8 GB | ~8 GB | Only with `gpt-oss` or `llama3.2`: Gemma 4 looks at images itself, and read far more of them right when the two were compared. Loaded at the first picture, not as he starts. |
| `mxbai-embed-large` (embeddings) | ~1 GB | ~2 GB | Finds his memories and what is in your documents, whatever he thinks with. Ollama keeps it as long as the others (`OLLAMA_KEEP_ALIVE`). |
| Stable Diffusion XL (image gen) | ~8 GB | ~8 GB | First run downloads ~7 GB of weights. On the graphics card only while a picture is made: without room for it there, Ollama lets go of its models first, and loads them again for the next answer. Kept in RAM for ten quiet minutes. Not viable on CPU. |
| Kokoro (his voice) | none | ~0.2 GB | Runs on four of the processor's cores, and takes about half as long as the speech lasts. Let go after ten quiet minutes, as Whisper (his hearing) is. |
| Coqui XTTS v2 (his voice, the other choice) | ~2 GB | ~4 GB | First run downloads ~2 GB of weights, once you have agreed to its licence ([`COQUI_TOS_AGREED`](#voice-and-transcription)). |

The `gemma4-fritz`, `gpt-oss`, `llama3.2` and `llava` figures are as loaded at the
modelfiles' 32k context (`num_ctx 32768`), measured with Ollama 0.40.16
(`llava` with 0.40.25). Ollama sets aside more than that when it decides
whether a model fits: about 14 GB for `gpt-oss`.

**Recommended baseline for the full feature set:**
- GPU with ≥ 12 GB VRAM, or 16 GB for `gpt-oss` (RTX 4080/4090, or two smaller GPUs)
- 32 GB system RAM
- 20 GB free disk for models and Chroma data

**With `gpt-oss` on a 16 GB GPU, set `FAST_OLLAMA_MODEL=gpt-oss` too.** At the modelfiles' 32k
context, `gpt-oss` and `llama3.2` don't fit together (see the table). Every
turn ends with the fast model pulling memories out of it, which evicts
`gpt-oss`, so the next message waits for it to load again.
Measured on an RTX 5080 Laptop GPU (16 GB), four turns each: 14.2 s on average
to the first word with `llama3.2` as the fast model, 4.7 s with `gpt-oss` in
both roles, which pulled memories out of the turns as well. Add
`OLLAMA_KEEP_ALIVE=-1` if nothing else needs the GPU while Fritz runs: then
`gpt-oss` never unloads, and replies start within about a second. Five minutes
after he stops, Ollama lets go of it.

**To keep down the RAM Ollama holds** (optional), give Ollama two settings of
its own. For each prompt it has read it keeps what would let it go on from
there, in the PC's RAM and beside what a model takes of the graphics card: with
Gemma 4 it was seen to hold 17.6 GiB of them. `LLAMA_ARG_CTX_CHECKPOINTS=8` is how
many states of one prompt it keeps (32 without it), and
`LLAMA_ARG_CACHE_RAM=4096` how many MiB of other prompts (8192). Over the same
ten messages Gemma 4's process then held at most 5.6 GiB of RAM, not 9.2, and
answered as soon. Now and then a conversation picked up again is read afresh,
which takes about a second. They are for everything Ollama runs, not only Fritz.

- **Windows:** where the desktop app runs his brain, turn on *Keep Ollama's
  memory use down*, beneath his models in setup or in Settings › Brain; or do as
  below. Then quit Ollama by its icon near the clock, and start it again.

  ```powershell
  setx LLAMA_ARG_CTX_CHECKPOINTS 8
  setx LLAMA_ARG_CACHE_RAM 4096
  ```

- **Linux:** `sudo systemctl edit ollama`, with an `Environment="…"` line for
  each under `[Service]`, then `sudo systemctl restart ollama`.
- **macOS:** `launchctl setenv` with each name and value, then quit Ollama and
  start it again. A Mac forgets them as it restarts, so do it again then.

They go to Ollama, so in Fritz's `.env` they do nothing. Ollama hands them on to
the server it runs, but its documents list neither, so an update could stop
heeding them: [`scripts/ollama_costs.py`](#what-does-he-cost-this-pc) says what
it holds, and the most it may.

**Minimum for text-only operation (no image gen, no GPU):**
- 16 GB RAM
- Use `FAST_OLLAMA_MODEL` for both thinking and fast roles (set both env vars to `llama3.2`)
- Leave out the `image` extra ([Installation](#installation)): without it he makes no pictures and fetches nothing for them

---

## Prerequisites

These are for running him from this repository. The [installer](#install) needs none of them but Ollama, and a Discord bot if you want him there, and its setup helps with both.

### 1. Python 3.12 or 3.13
Not 3.14 or later yet: some of the packages, at the versions he is pinned to,
have nothing for it. He is tested on 3.12, and all of them are there for 3.13
too. [python.org](https://www.python.org/downloads/)'s first button gives a
newer one, so ask for it by name:
- **Windows**: `winget install Python.Python.3.12`
- **macOS**: `brew install python@3.12`
- **Linux**: `python3.12` and `python3.12-venv`, or what your distribution calls them

### 2. Ollama (required — run natively on your host)
Ollama is **not** included in Docker Compose. Install it directly:

| Platform | Installation |
|---|---|
| Windows | Download from [ollama.com/download/windows](https://ollama.com/download/windows) |
| macOS | `brew install ollama` or [ollama.com/download/mac](https://ollama.com/download/mac) |
| Linux | `curl -fsSL https://ollama.com/install.sh \| sh` |

After installing, pull the required models:
```bash
ollama create -f modelfiles/gemma4-12b-modelfile.txt gemma4-fritz
ollama run gemma4-fritz /bye

ollama pull mxbai-embed-large
```
For `gpt-oss` instead of Gemma 4, about 14 GB more, make it too, and set
`THINKING_OLLAMA_MODEL` and `FAST_OLLAMA_MODEL` to `gpt-oss`. It can't look at
images, so `llava`, about 5 GB more, does that for him:
```bash
ollama create -f modelfiles/gpt-oss-20b-modelfile.txt gpt-oss
ollama create -f modelfiles/llava-modelfile.txt llava
ollama run gpt-oss /bye
ollama run llava /bye
```
For a PC without a large graphics card, make `llama3.2` instead, and set both
settings to it (`llava` is for it too, if he is to look at images). Made so, and
not only pulled, it has the context he needs:
```bash
ollama create -f modelfiles/llama3.2-modelfile.txt llama3.2
```

### 3. FFmpeg (optional, for hearing voice notes)
He hears a voice note without it too, with faster-whisper's own decoder, and needs none to speak.
- **Windows**: `winget install Gyan.FFmpeg`, or put `ffmpeg.exe` and `ffprobe.exe` in the folder Fritz is started in. Docker builds install FFmpeg via `apt-get`.
- **macOS/Linux**: `brew install ffmpeg` or `apt-get install -y ffmpeg`

### 4. A Discord bot (to have him on Discord)
On [Discord's developer page](https://discord.com/developers/applications) press *New Application* and give it the name he should have. Under *Bot*, press *Reset Token* and copy what it shows: that is `DISCORD_BOT_TOKEN`. He needs none of the *Privileged Gateway Intents*, and with *Public Bot* off only you can add him to a server. For his picture, press the icon at the top of *Bot* and choose [`discord_art/avatar.png`](discord_art/avatar.png); he never changes it himself.

Then ask him into your server, with your application's ID in this address:
```
https://discord.com/oauth2/authorize?client_id=<application id>&scope=bot+applications.commands&integration_type=0&permissions=651185764813824
```
It asks for what he uses there: to see channels, to write in them and in their threads with files and links' previews, to read what was written before, to join voice channels and speak, to send voice messages, to put up polls and to make events.

---

## Installation

### Option A — Run natively

```bash
git clone <repository-url>
cd MisterFritz

# Windows:
py -3.12 -m venv .venv
.venv\Scripts\activate
# macOS/Linux:
python3.12 -m venv .venv
source .venv/bin/activate

pip install -c requirements.txt -e .
```

That installs the core, at the versions `requirements.txt` pins. **It is
deliberately torch-free** — Discord, the agent, memory, document RAG and the
admin/chat panel, with none of the multi-GB GPU stack. Run it again after each
`git pull`, with the extras you have. Optional features live in extras:

| Extra | Enables | Pulls torch |
|---|---|---|
| `voice` | Whisper transcription, and Coqui XTTS for `/voice` | yes |
| `image` | `/gen` image generation (SDXL) | yes |
| `ocr` | OCR fallback for scanned PDFs | yes |
| `telegram` | `main_telegram.py` | no |
| `dev` | pytest, coverage, ruff | no |

```bash
pip install -c requirements.txt -e ".[voice]"          # one extra
pip install -c requirements.txt -e ".[voice,image]"    # several
pip install -c requirements.txt -e ".[all]"            # everything
```

`pip install -r requirements.txt` installs all of that but `dev`, as the Docker
image does: on Linux about 4.5 GiB to fetch, and 8.5 GiB on disk.

**An extra that pulls torch needs the right torch first.** PyPI's own is for the
processor alone on Windows, and on Linux brings CUDA, wanted or not. So on
Windows with an NVIDIA card, or on Linux without one, install it before the
extra, and at the version he is pinned to: any other, the extra replaces.

```bash
# Windows, with an NVIDIA card
pip install torch==2.9.1 torchvision==0.24.1 torchaudio==2.9.1 --index-url https://download.pytorch.org/whl/cu128

# Linux, without one
pip install torch==2.9.1 torchvision==0.24.1 torchaudio==2.9.1 --index-url https://download.pytorch.org/whl/cpu
```

On a Mac, `image` can't be installed, nor `all`, which has it: xformers has no
build for one. PyTorch has none for an Intel Mac, so `voice` and `ocr` need
Apple silicon there. Nor has cryptography, which he can't do without: on an
Intel Mac pip builds it, for which it needs Rust and OpenSSL.

Without an extra its feature is unavailable, and nothing else is: he offers no
pictures, `/gen` tells whoever asks what it takes, and scanned-PDF OCR is
skipped. `/voice` needs none: it speaks with
[what the desk speaks with](#voice-and-transcription), once that is fetched.

> Dependencies are declared in `pyproject.toml`'s `[project]` table;
> `requirements.txt` is the pinned lock of that set. Add new dependencies to
> `pyproject.toml` first. Do **not** regenerate the lock with
> `pip freeze > requirements.txt` — that is how a 2016-era neuroimaging stack
> got in, and `tests/test_packaging.py` will fail if it comes back.

**Configure him.** The fastest path is the interactive setup wizard, which
finds Ollama, asks whether he thinks with Gemma 4 or `gpt-oss` and gets that
ready with the other models he needs, has Discord check your bot's
token, takes you as the owner if the bot is yours, and writes a complete
`.env` for you:

```bash
python scripts/setup.py
```

It's idempotent — safe to re-run if you only need to update one value. It uses
only the Python standard library so you can run it before `pip install`.

It asks for a Discord bot's token and doesn't go on without one. To run him
without Discord, or if you'd rather configure by hand, copy the template and
fill in the required fields (for a first install: over a `.env` you have, the
copy would take your settings away):

```bash
cp .env.example .env
```

```dotenv
# .env
DISCORD_BOT_TOKEN=your_token_here
# Your numeric Discord ID, not your username — see the Identity section.
ROOT_USER=discord-123456789012345678
OLLAMA_HOST=http://127.0.0.1:11434
```

> All config previously in `config.json` is now read from environment variables.
> `config.json` still works as a fallback, but `.env` is the preferred approach.

**Start him:**
```bash
python main_discord.py
```

The admin panel, the web chat and the desktop companion are served before he
logs in to Discord. While Discord can't be reached he keeps trying, every
minute at the longest, and they work meanwhile; schedules start once he is
logged in and connected. A token Discord refuses ends him with exit status 3, and a line
saying what to change.

**Or run the web surfaces without Discord.** `main_local.py` serves the admin
panel and the web chat (and, with `COMPANION_ENABLED`, the [desktop
companion](#desktop-companion)) with no Discord login.
It needs `ADMIN_PANEL_PASSWORD` and `ROOT_USER` (plus `CHAT_PASSWORD` for the web
chat's sign-in), not `DISCORD_BOT_TOKEN`. Run it *instead of* `main_discord.py`,
never beside it: the two share ports, the conversation database and the memory
store. Each locks the memory store (`brain.lock` in `CHROMA_DB_PATH`) as it
starts, as `main_telegram.py` does, so whichever you start second refuses and
says which one is already running; stop that one first. Two cases the lock
does not cover: the Docker Compose bot (Option B) shares `./chroma_store` with
the host through its bind mount, and Docker Desktop's file sharing may not
carry the lock across, so stop it (`docker compose stop misterfritz`,
after which it stays stopped until you start it again) before running one
here; and on a filesystem that cannot lock at all, a brain starts with a
warning instead of refusing. Reminders you ask for at the desktop app show there
([Reminders at the desk](#reminders-at-the-desk)). Schedules made on Discord
run under `main_local.py` too, but have no channel to be posted in: each comes to
the desks connected as its owner, and is skipped when there is none.

```bash
python main_local.py
```

---

### Option B — Docker Compose (app + monitoring)

Ollama must still be running natively on your host. The compose stack runs `main_discord.py`, with Prometheus and Grafana beside it.

Two things it can't do as it comes. It publishes no port for the admin panel, the web chat or the desktop app, which answer inside the container alone: for those, use Option A or the installer. And it gives him no graphics card, so `/gen` and XTTS run on the processor there, which is too slow for pictures.

```bash
cp .env.example .env   # at the first install only: then fill in DISCORD_BOT_TOKEN and ROOT_USER

docker compose up -d
```

| Service | URL |
|---|---|
| Grafana | http://localhost:3000. Log in as `admin`, with the password `admin` or what `GRAFANA_PASSWORD` in `.env` says. It has Prometheus as its source already, and no dashboard yet |
| Prometheus | http://localhost:9090 |

Leave `OLLAMA_HOST` in `.env` as it is: inside his container he calls your PC's own Ollama by the name Docker has for the PC (`host.docker.internal`). Set it only for an Ollama on another PC.

> On Linux, Ollama also has to listen where a container can reach it, for as installed it answers its own PC alone: `sudo systemctl edit ollama`, with `Environment="OLLAMA_HOST=0.0.0.0"` under `[Service]`, then `sudo systemctl restart ollama`. That answers your whole network too, unless a firewall says otherwise. (From Ollama's documents: it hasn't been tried here.)

#### What is on disk, and what to back up

What he keeps is bind-mounted, so `docker compose down` and image updates do not take it with them (what he downloads for `/gen` and XTTS isn't, and a new container fetches it again):

| Host path | Holds |
|---|---|
| `./data/fritz.db` | Conversation history (LangGraph checkpoints), schedules, relay messages **and the block list**, identity aliases, who has a workspace, and Guild Wars 2 keys, sealed |
| `./data/workspaces/` | Per-user sandboxes from `/workspace enable` |
| `./data/audit.log` | `/forget` and `/export` events, kept so a deletion is reconstructable after the data is gone, and the rest of what `AUDIT_LOG_PATH` records |
| `./chroma_store/` | Semantic memories and the document index |
| `./input/`, `./output/` | The watched folder, and generated images |

`./data` is the one to back up: it is the only place a lost file cannot be rebuilt from something else. The block list is the sharpest example — [DECISIONS.md](plans/DECISIONS.md) #22 deliberately keeps a block out of `/forget all` so that a privacy command can never be a safety regression, and before these mounts existed a container restart undid someone's block with no command run and no audit line.

If you make the web chat reachable in a container of your own, set `CHAT_COOKIE_SECRET` in `.env` too. Left unset, the web chat generates a signing key into `.chat_cookie_secret` in the working directory, which goes with the container when it is made anew — so every chat session is silently signed out. `openssl rand -hex 32` is a fine value.

> **Upgrading an existing compose deployment?** Nothing to move. `./chroma_store`, `./input` and `./output` keep the paths they always had. Earlier versions mounted `./chat_history.db`, which nothing in the codebase ever opened — Docker will have created an empty **directory** of that name on your host, and you can delete it. The database itself was never on the host at all, so the first `docker compose up` after this change starts a fresh `./data/fritz.db`; a conversation history from before it is not recoverable, because it was being destroyed on every `down`.

---

## Configuration Reference

All settings can be set as environment variables or in a `.env` file. `.env.example` carries the same list with the longer reasoning behind each default; this table is the index.

### Identity and access

| Variable | Default | Description |
|---|---|---|
| `DISCORD_BOT_TOKEN` | — | **Required** for `main_discord.py`. Your Discord bot token. `main_local.py` runs without it. |
| `ROOT_USER` | — | **Required.** Canonical identity with admin privileges (`/workspace set`, `/schedule list_all`, and `execute_command` while `EXEC_REQUIRE_ADMIN` is on). Use `discord-<your numeric id>`, not your username — see [Identity](#identity). Without Discord it is your desk's identity, such as `desktop-nick-pc`, as the desktop app writes it for the brain it runs. |
| `DISCORD_ALLOWED_GUILDS` | — | The Discord servers he stays in: their numeric ids, with commas between them. He leaves any other, once he has told `ROOT_USER`: those he is in already as he starts, and any he is added to. Unset, he stays wherever he is added. An entry that is no id stops him at the start, and a list with none of his servers in it is taken for a mistake: he stays, and says so. |
| `ADMIN_USERS` | — | Comma-separated additional admin identities, same canonical form. Anyone listed gets the same powers as `ROOT_USER`. |
| `THREADS_PER_CHANNEL` | `false` | One conversation thread per channel instead of one per person. Turning it on branches every existing conversation — see [Identity](#identity). |
| `ADMIN_LEGACY_NAME_MATCH` | `false` | Also match `ROOT_USER`/`ADMIN_USERS` against display names. Compatibility shim only; with it on, taking your username takes your admin rights. |
| `IDENTITY_LINKS` | — | `web-alice=discord-123,desktop-nick-pc=discord-123` — treat one identity as another, so what Fritz remembers of you follows you across surfaces (the web chat shares the conversation too while `THREADS_PER_CHANNEL` is off; a desk keeps its own). All on one line. Checked at startup, which says what it read — see [Desktop companion](#desktop-companion). What an alias kept before its link stays under it until [`merge_identity.py`](#linking-an-identity-you-already-used) moves it. |
| `ADMIN_PANEL_PASSWORD` | — | Set to enable the web admin panel. Leave unset to disable. |
| `ADMIN_PANEL_PORT` | `8001` | Port for the admin panel. Bound to `127.0.0.1` only — use SSH port forwarding for remote access. |

### Desktop companion settings

For the desktop app of [plan 14](plans/14-desktop-companion.md); [Desktop companion](#desktop-companion) says how to set it up. All five are live. Three rules are enforced: a `COMPANION_BIND` that is a wildcard or no IP address, `COMPANION_ENABLED` without `COMPANION_TOKEN`, and an unknown `COMPANION_TTS` each refuse to start.

| Variable | Default | Description |
|---|---|---|
| `COMPANION_ENABLED` | `false` | Serves the `/companion` WebSocket the desktop app talks to, at `ws://127.0.0.1:ADMIN_PANEL_PORT/companion`. It runs in the admin panel's web server, so it needs `ADMIN_PANEL_PASSWORD` set as well. |
| `COMPANION_TOKEN` | — | The only gate on `/companion`: the panel's Basic auth and same-origin checks do not apply to a WebSocket. Deliberately separate from `CHAT_PASSWORD` and `ADMIN_PANEL_PASSWORD`. Whoever holds it can be any desk, and a desk `IDENTITY_LINKS` links to you is you: your memories, your name, your desk conversation, and with a Guild Wars 2 key registered, your account through his GW2 tools. Required when `COMPANION_ENABLED` is true; use at least 32 random characters. |
| `COMPANION_MAX_CLIENTS` | `2` | Desktop clients connected at once. One more is turned away (close code 4409). |
| `COMPANION_TTS` | `local` | Who speaks his replies to what you said aloud (a typed question is answered in the bubble alone, unless the desktop app's Settings › Voice › *Read typed answers aloud* is on): `local`, the desktop app voicing the sentences the brain sends it with Kokoro, once its voice is fetched (see [Talking to him](#talking-to-him)); `xtts`, the brain itself, not built yet, so nothing is spoken and Fritz warns at startup; or `off`. |
| `COMPANION_BIND` | `127.0.0.1` | A second address `/companion` alone listens on, for a desk on another PC: one IP address of this PC, its Tailscale address ([From another PC](#from-another-pc)). The panel, the chat and `/companion` itself stay on `127.0.0.1`; left there, nothing more listens. Refused: a host name, brackets, a port or an IPv6 zone, the `::ffff:` form of an IPv4 address, and any address meaning "every interface" (`0.0.0.0`, `::` and their other spellings) or an empty value. An address outside Tailscale's ranges is warned about. |

### Google, read-only

Fritz reading your Gmail, Drive and Google Calendar ([Google, read-only, yours alone](#google-read-only-yours-alone)). Sign in with `python scripts/setup.py --google` ([Signing in](#signing-in-to-google)); until then the tools are offered but make no call. With `GOOGLE_MCP_ENABLED` on, Fritz warns at startup while `GOOGLE_USER_EMAIL` or the OAuth client is missing.

| Variable | Default | Description |
|---|---|---|
| `GOOGLE_MCP_ENABLED` | `false` | Starts [workspace-mcp](https://github.com/taylorwilsdon/google_workspace_mcp) as the brain starts, read-only, and offers its Gmail, Drive and Calendar tools on your turns alone (`ROOT_USER`). |
| `GOOGLE_MCP_COMMAND` | `uvx` | The program that runs workspace-mcp: `uvx` (which fetches workspace-mcp 2.8.0 itself), or the path of a `workspace-mcp` installed with pip in a venv of its own. Left at `uvx` with `FRITZ_GOOGLE` set, the brain runs the one there instead. |
| `GOOGLE_USER_EMAIL` | — | Your Google address. workspace-mcp asks for it on every call; the brain gives it, and the model is never told it. |
| `GOOGLE_WEB_ENABLED` | `false` | Lets a web chat linked to you use those tools too. A web chat's name is typed, not proven, so anyone with `CHAT_PASSWORD` could read your mail there; Fritz warns at startup while it is on. |
| `GOOGLE_DOCS_SUGGEST` | `false` | Lets him put suggestions on a Google Doc you share with him, when you ask, with a Google account of his own: `python scripts/setup.py --google-docs` ([below](#letting-him-suggest-on-your-docs)) makes that and sets this. |
| `GOOGLE_OAUTH_CLIENT_ID` | — | The OAuth client (a *Desktop app* client) you make for it in Google Cloud. Handed to workspace-mcp, and to Google itself for the sign-in above. |
| `GOOGLE_OAUTH_CLIENT_SECRET` | — | That client's secret, handed to the same two. |
| `GOOGLE_MCP_CREDENTIALS_DIR` | `%APPDATA%\com.divora.fritz\google`, or `~/.config/com.divora.fritz/google` where there is no `%APPDATA%` | Where workspace-mcp keeps the tokens Google gives it at sign-in, and its log. Never inside the repository. Unset, the brain the desktop app runs keeps them in `FRITZ_GOOGLE_TOKENS`. |
| `FRITZ_GOOGLE` | — | Set by the desktop app for the brain it runs, once it has fetched workspace-mcp for him (plan 25): the folder whose `lib` holds it. The brain's own Python then runs workspace-mcp from there, shut off from his own packages, unless `GOOGLE_MCP_COMMAND` names a program of yours. Leave it alone elsewhere. |
| `FRITZ_GOOGLE_TOKENS` | — | Set by the desktop app for the brain it runs: `google-tokens` in its folder, where it keeps Google's tokens unless `GOOGLE_MCP_CREDENTIALS_DIR` says. So it shares no sign-in with a brain you run yourself, each its own client's. Leave it alone elsewhere. |

### Guild Wars 2

For [plan 15](plans/15-guild-wars-2.md): Guild Wars 2, for those who give Fritz their own API key and no one else ([Guild Wars 2 accounts](#guild-wars-2-accounts)).

| Variable | Default | Description |
|---|---|---|
| `GW2_ENABLED` | `false` | `/gw2` on Discord and the host command, for users to register their own API key, and Fritz's Guild Wars 2 tools for those who have; `/forget all`'s description then names the key. |
| `GW2_KEY_SECRET` | — | The secret that seals registered keys, and his sign-in to [Plex](#fritz-and-your-plex-server), at rest, for containers: at least 32 characters, set in the container's or the host's environment, never in a `.env` beside the database (while it is set, Fritz warns if it is also in one, or in a `.env.bak*`). With Docker Compose, export it in the shell that runs `docker compose`: `docker-compose.yml` passes it through. Unset on Windows, Fritz keeps a random one of its own, DPAPI-protected, in `%LOCALAPPDATA%\com.divora.fritz\gw2-secret.bin`. Elsewhere, without it, every registration is refused before the key is sent anywhere, and Fritz says so at startup. |
| `GW2_IN_PUBLIC` | `false` | Lets Guild Wars 2 tools answer where others can read it, and shows the model earlier Guild Wars 2 answers there: a guild channel, `/voice`, a Telegram group, a scheduled post to a channel. |
| `GW2_WEB_ENABLED` | `false` | Lets the web chat use a key linked to the name typed there. A web chat's name is typed, not proven, so anyone with `CHAT_PASSWORD` could use it; Fritz warns at startup while it is on. |

### Plex

Fritz can be let into the Plex server on this PC, and finds films there ([Plex](#fritz-and-your-plex-server)).

| Variable | Default | Description |
|---|---|---|
| `PLEX_ENABLED` | `false` | Fritz looks at the server as he starts and says in his log how it stands, and finds films there for you and those you name. While it is off he asks nothing of it. For the brain the desktop app runs, Settings › Plex has the switch. |
| `PLEX_URL` | `http://127.0.0.1:32400` | Where the server answers. The key to it goes there with every call, so Fritz warns at startup if it is on another PC over plain `http`. For one there, use the `https` address Plex gives it, which ends in `plex.direct`: its certificate is for that name alone. In a container, the PC's own server is `http://host.docker.internal:32400`. |

### The desk's widgets, and the time

What the brain feeds a desktop app that asks for widgets (plan 14, PR 14): the clock, the weather, and his desk (the last question and answer at a desk, and the note he leaves himself there); and, to your own desks with Google on, your agenda and your inbox (PR 17); and three that wait to be asked for: your next reminder, your card of the day, and your day in Guild Wars 2 (plan 28, F14). See [Widgets](#widgets).

| Variable | Default | Description |
|---|---|---|
| `SCHEDULE_TIMEZONE` | the host's zone | The zone Fritz keeps time in: the desk's clock, and the zone a schedule is made in. Each schedule keeps the zone it was made in, so `0 9 * * *` stays 9am there across a daylight-saving change, a move of the host, or a later change to this; `/schedule list` shows it. (On the nights the clocks change, a cron in the hour they go back fires twice, and one in the hour they skip fires an hour late.) A schedule made before Fritz kept zones keeps the host's, as does one whose zone a new host doesn't know. An IANA name, spelled exactly, such as `America/Chicago`. One the machine doesn't know refuses to start. In Docker the host is the container, so UTC unless you set this (or `TZ`). |
| `WEATHER_LATITUDE` | `35.85` | Where the desk's weather is for, in degrees (Murfreesboro, Tennessee, by default). Sent to [Open-Meteo](https://open-meteo.com) (no key) every 15 minutes while a desk asks for weather (every 2 while the fetch fails), with nothing but the units and what to report. Set it and `WEATHER_LONGITUDE` both empty for no weather; one without the other refuses to start. |
| `WEATHER_LONGITUDE` | `-86.39` | See `WEATHER_LATITUDE`. |
| `WEATHER_PLACE` | *(unset)* | What the weather's place is called, after its numbers: `48.85,2.35 Paris, Île-de-France, France`. The desktop app writes it as you choose a town, and the brain sends the name with the weather for the desk's card to name the town. Only while its numbers are `WEATHER_LATITUDE`'s and `WEATHER_LONGITUDE`'s as written there; unset, the default place is called Murfreesboro, Tennessee. |
| `WEATHER_UNIT` | `fahrenheit` | `fahrenheit` (wind in mph) or `celsius` (km/h). |

### Models and Ollama

| Variable | Default | Description |
|---|---|---|
| `OLLAMA_HOST` | `http://127.0.0.1:11434` | Where Ollama is. Set in the PC's own environment, it goes before `.env`'s. `0.0.0.0`, which has Ollama serve your network, is this PC to him. |
| `THINKING_OLLAMA_MODEL` | `gemma4-fritz` | Primary reasoning model: Gemma 4, or `gpt-oss` |
| `FAST_OLLAMA_MODEL` | `gemma4-fritz` | Fast model for quick tasks |
| `EMBEDDING_MODEL` | `mxbai-embed-large` | Embedding model for ChromaDB |
| `VISION_MODEL` | — | What looks at the images he is sent. Blank is what he thinks with, if that is a Gemma 4 (a model named `gemma4…`, as `gemma4-fritz` is), and `llava` if not. Name a model to have that one look, whatever he thinks with. Setup used to write `llava` here for everybody: blank it, or run `python scripts/setup.py` again, to have Gemma 4 look. |
| `OLLAMA_TIMEOUT` | `120` | The longest Ollama may be silent on one request, in seconds. Hung-model protection; it bounds one request, not a whole turn, and an answer that comes as it is written starts it anew at each piece. |
| `ANSWER_MAX_TOKENS` | `4096` | The most one answer may hold, in tokens: his words, the thinking of a model that thinks, and any tool call, a file he writes included. That is some 35 seconds of Gemma 4 on a fast card, and three times the longest page of code it has written him. A model that can't stop is ended there: he says he ran on, or, if it was inside a tool call, the call isn't run and he is asked once more, and says so if that runs on too. Raise it for a model that thinks at length, or to have him write files of over some 12,000 characters in one go; `0` is no limit. |
| `OLLAMA_KEEP_ALIVE` | `5m` | How long Ollama keeps a model resident after the last request. `-1` pins his models while he runs — fastest, but the VRAM stays consumed; as he stops he has Ollama keep them five minutes more and then let go (one that is killed can't, and Ollama holds them until it is quit) — and `0` unloads after each request. Accepts a duration (`30s`, `5m`, `1h`) or a whole number of seconds (`-1`, `0`, `300`). |
| `OLLAMA_THINK` | — | Whether the thinking, fast and vision models think before they answer, on every call. Blank turns it off for a Gemma 4 (a model named `gemma4…`, as `gemma4-fritz` is), which then took 2.4 s a turn rather than 7.8 s, with the right tool every time, and leaves any other to its own way: gpt-oss thinks. `false` turns it off for any model that can stop. gpt-oss takes a level instead, so leave this blank for it. Anything else stops the brain at start, saying so. |

### Conversation, memory and streaming

| Variable | Default | Description |
|---|---|---|
| `SUMMARIZE_THRESHOLD` | `30` | Messages in a conversation before the agent summarises and trims. The newest twelve stay (half of this, where that is fewer), and the summary is of the others. |
| `SUMMARIZE_ASYNC` | `true` | Run summarisation on a background thread rather than blocking the reply that crossed the threshold. |
| `HISTORY_TOKEN_BUDGET` | `4096` | Token budget for the conversation history fed to the agent each turn. `0` disables the window and sends only the latest message. |
| `MODEL_CONTEXT` | `32768` | The context of his thinking model, in tokens: the `num_ctx` its modelfile gives it. When a turn looks up more than fits, he leaves out the oldest of it and says so; Ollama would drop what came first, your question with it, and say nothing. Change it if you give the model another. `0` leaves it to Ollama. |
| `AGENT_RECURSION_LIMIT` | `40` | Super-steps allowed in one agent turn; a tool call costs two, so this allows about 19. It is the stop on a model that has started looping — LangGraph's own default is 10007. |
| `MEMORY_INJECT_MAX_CHARS` | `1500` | Room, in characters, for the memories that go with your message unasked: the eight nearest to what you said, at most. What goes with a message is read anew each time, and much more than this has a local model read everything before it again too. |
| `MEMORY_EXTRACT_MIN_USER_CHARS` | `20` | Shortest user message that triggers automatic memory extraction. Short turns are skipped to save an LLM call. |
| `MEMORY_EXTRACT_MIN_REPLY_CHARS` | `40` | The same floor for Fritz's reply. |
| `SCRAPE_MAX_CHARS` | `8000` | Cap on what `scrape_web` returns to the agent, for the same reason as the memory blob. |
| `STREAM_MIN_CHARS` | `1` | Characters buffered before the streaming callback fires. Raise to coalesce deltas. |
| `DISCORD_STREAM_MIN_INTERVAL` | `1.5` | Minimum seconds between Discord message edits while a reply streams. |
| `DISCORD_FILE_MAX_MB` | `25` | The largest file he takes with a message on Discord, in MB. A text file is read up to 100 KB, whatever this is. |
| `DISCORD_RECORDING_MAX_MIN` | `10` | The longest recording he listens to on Discord, in minutes. He listens on the processor unless `WHISPER_DEVICE=cuda`, and others wait meanwhile. |
| `BLOCKING_POOL_SIZE` | `8` | Workers in the shared pool that keeps LLM, STT and TTS work off the Discord event loop. One turn occupies one worker for its whole duration. |
| `IMAGE_GEN_MAX_CONCURRENCY` | `1` | Concurrent SDXL renders. GPU-bound; keep at 1 unless you have VRAM to spare. |
| `TTS_MAX_CONCURRENCY` | `1` | Replies made into speech for Discord at once, `/voice`'s, the voice notes' and those to what is asked in a voice channel's chat together. Each voice says one line at a time whatever this is. |

### Documents, memory store and databases

| Variable | Default | Description |
|---|---|---|
| `DOC_STORAGE_DESCRIPTION` | `anything you don't know about.` | Hint for when the agent queries documents |
| `DOC_FOLDER` | `./input` | Directory watched for RAG documents: `.docx`, `.pdf`, `.xlsx`, `.csv`, `.txt` and `.md` |
| `DOCUMENTS_SHARED` | `false` | Whether everybody who can talk to him may have those documents searched, or you alone (`ROOT_USER`, by any account linked to it). Shared, whoever asks may be told what is in them, on Discord too. Not shared, `/lore` in a server is answered for your eyes only, and refuses everybody else; what you ask him yourself in a channel he still answers there, but not in the same turn as reading a page, or with somebody else's message (a reply to it, or *Ask Fritz about this*): that could have been written to have him read them out. |
| `DOC_MAX_FILE_MB` | `100` | Largest file the watched folder will hand to a document parser. The parsers are the only place Fritz reads a format he did not write, and pypdf's advisory history is almost entirely malformed-input denial of service — so this bounds what an unknown document can make one allocate. An over-sized file is skipped and logged, and is **not** recorded as indexed, so shrinking it is enough to have it picked up. It does not stop a small crafted file from sending a parser into a loop. |
| `AUTO_DOWNLOAD_NLTK` | unset (`unstructured` treats that as true) | Read by `unstructured`, not by Fritz. Importing its tokenizer downloads two nltk corpora, so ingesting one `.docx` reaches the network. The Docker image bakes the corpora and sets this to `false`. Set it `false` natively only if you already have `punkt_tab` and `averaged_perceptron_tagger_eng` — without them, ingesting a `.docx` or `.xlsx` raises `LookupError`. So it does, since nltk 3.10.4, on Linux or a Mac where other accounts can write to the folder they are in: the log says *Refused, writable by other accounts*, and `chmod -R go-w ~/nltk_data` mends it. `unstructured` would also tell its makers its version, your system and whether you have an NVIDIA card each time it is loaded: Fritz turns that off (`SCARF_NO_ANALYTICS`), whatever `.env` says. |
| `CHROMA_DB_PATH` | `./chroma_store` | ChromaDB persistence path. Treat it as code rather than data: Chroma builds an embedding function named in a collection's own schema and calls it on every write, so a store from somewhere else can decide where your text is sent. Fritz refuses one that names an embedder. |
| `CHROMA_COLLECTION_NAME` | `word_docs_rag` | Collection holding the document index. |
| `ANONYMIZED_TELEMETRY` | `FALSE` (set in `.env.example`) | Chroma's own product telemetry, read by Chroma directly. The pinned chromadb cannot send anything — its telemetry client is a no-op and the `posthog` dependency is gone — so this matters only if you pin an older one yourself. |
| `DB_NAME` | `fritz.db` | The unified database: conversation checkpoints, schedules, relay rows and blocks, identity aliases, workspaces, polls, the banner his own took the place of on Discord, decks of cards, the day's lock, games that are still on and the almanac's post, and Guild Wars 2 keys, sealed. |
| `CHAT_DB_NAME` | `DB_NAME` | Override to split conversation history into its own file. |
| `SCHEDULE_DB` | `DB_NAME` | Override to split off all of that but the conversations: the schedules, and with them the relay and its blocks, the aliases, the workspaces, the polls, the banner that was there before his, the decks, the day's lock, the games and the Guild Wars 2 keys. |
| `WORKSPACES_ROOT` | `./workspaces` | Parent directory for per-user sandboxed workspaces created via `/workspace enable`. |
| `CHROMA_PATH` | `chroma_store` | Read only by `migrate_identity.py`, as the default for its `--chroma` argument. |

### Relay settings (`/tell`)

See [Direct-message relay](#direct-message-relay) for what the feature does.

| Variable | Default | Description |
|---|---|---|
| `RELAY_ENABLED` | `true` | Master switch for `/tell` and everything around it. On by default. It sends a DM to somebody who did not ask for it, so leaving it on is a decision about your server; set `false` to turn it off. Turn the feature off here rather than by zeroing a count. |
| `RELAY_AGENT_TOOL_ENABLED` | `false` | The relay tool: ask Fritz in a message to tell someone something, and he words it and carries it as `/tell` does. Off unless set; needs `RELAY_ENABLED` as well, and Fritz warns at startup if it is set without. |
| `RELAY_MAX_BODY_CHARS` | `1000` | Longest message `/tell` will carry. |
| `RELAY_MAX_PER_SENDER_PER_HOUR` | `10` | Per-sender rate limit — stops one person nagging. |
| `RELAY_MAX_INBOUND_PER_RECIPIENT_PER_HOUR` | `10` | Per-recipient inbound limit — the only one that constrains many senders targeting one person. |
| `RELAY_REPLY_WINDOW_MIN` | `1440` | How long a delivered message stays answerable, in minutes. |
| `RELAY_RETENTION_DAYS` | `30` | How long relay rows, message bodies included, are kept before the retention sweep deletes them. Keep this longer than the reply window, or a message can still be answerable after its body is gone. |

### Scheduling

| Variable | Default | Description |
|---|---|---|
| `SCHEDULE_MIN_DELAY_MIN` | `1` | How soon a one-shot reminder may be, in minutes from when it is asked for. |
| `MAX_SCHEDULES_PER_USER` | `10` | Recurring schedules per person. An abuse cap; raise it for a trusted server. |

- **What comes on Discord is a new message**, so it notifies whoever has notifications on there; while he works on it he is seen typing. A one-off reminder ("remind me in ten minutes") also mentions you in a server, and only you. What `/schedule add` makes doesn't, unless you set its `ping`. In a DM neither needs to.
- **A one-off reminder has buttons there**: *Done*, *In 10 minutes*, *In an hour* and *Tomorrow at 9* (by the clock of `SCHEDULE_TIMEZONE`, and shown where you are; before five in the morning there it is the morning to come, so far from there it can be later the same day). A press leaves one small line in its place. Put off, it comes again word for word wherever it came before, your desk too, and is in `/schedule list` meanwhile. Only whom it is for can press them. One too long for one message has none, and a desk that showed the same reminder isn't told that you answered it on Discord.
- **An interval** is a number and `m`, `h` or `d` (`30m`, `2h`, `1d`), from a minute to ten years, and counts from when it was made, whenever he was last started.
- **A cron** is five fields: minute, hour, day, month and day of the week (`0 9 * * mon-fri`). Its hours are in `SCHEDULE_TIMEZONE`, kept with it. Days of the week can be names or numbers, where `0` and `7` are Sunday, and are kept as names. A schedule made before he read them so (the changelog says from which version) with a number there still runs a day later than the number says (`1` on a Tuesday), as it always has; `/schedule list` shows when, and making it again puts it right.
- **A one-off reminder is his own words**, written as he sets it and posted as they are: nothing is looked up when it fires and no model runs. What is to be done or looked up at a time, or to come again and again, is for `/schedule add`: he tells you so.
- **It is for when you say**: "in half an hour", "at 3 pm", "tomorrow at 9". A time of day is by the clock of `SCHEDULE_TIMEZONE`, so if you mean another place's, say so ("at 3 pm in Paris"). The time he answers with is shown where you are.
- **If the PC sleeps** through its moment, a one-off reminder comes as the PC wakes, and says when it was for; what `/schedule add` makes still runs if it is within three hours of it, once however many it missed, and otherwise waits for its next time. While Discord or the network is away he tries again, for ten minutes, or with a one-off reminder until it is posted.
- **If he is started again**, what `/schedule add` makes goes on, but not what fell due while he was off; a one-off reminder is kept in `fritz.db` until it is posted, so one that fell due meanwhile comes as he starts, and says when it was for. Without Discord it shows at a desk of yours, as one [set there](#reminders-at-the-desk) does.
- **To see what is set**, or take one away: `/schedule list`, which has the one-off ones too, or ask him. They don't count toward `MAX_SCHEDULES_PER_USER`.
- **When something goes wrong** with a schedule he says so, with a `ref` to look for in his log.

### File tools and `execute_command`

| Variable | Default | Description |
|---|---|---|
| `MAX_READ_LINES` | `500` | Lines returned by `read_file` per call, or about 8,000 tokens of the file if that is fewer; it says where to read on. |
| `MAX_FILE_SIZE_BYTES` | `1048576` | Largest file the file tools will read, edit or search. |
| `EXEC_ALLOWED_COMMANDS` | see `.env.example` | Allowlist of program names `execute_command` may invoke, matched on the bare `argv[0]` basename. The default list keeps interpreters, which means `execute_command` **is** arbitrary code execution for whoever can reach it — contained by the admin gate below rather than by argument parsing. |
| `EXEC_REQUIRE_ADMIN` | `true` | Restricts `execute_command`, and only that tool, to admins. The other five file tools stay open to every workspace holder, confined by path resolution. Only `false`, `0`, `no` or `off` turns it off, not an empty value, and he then warns of it each time he starts. |
| `EXEC_AFTER_THE_WEB` | `false` | Whether he may still run a command in a turn in which he has read a web page or searched the web. A page can be written to have him run one, so without it he writes the command out, and runs it if you ask for it in your next message. |
| `EXEC_ENV_PASSTHROUGH` | platform-specific | Environment variables passed to child processes. Everything else — the bot token, panel password, cookie secret — is dropped. Think twice about proxy and index URLs, which often carry credentials. |
| `EXEC_OUTPUT_TRUNCATE` | `10000` | How many characters of a command's output the model is given. Of longer output the middle is left out. |
| `EXEC_TIMEOUT_MAX` | `30` | Ceiling in seconds on the per-command timeout. Requests are clamped to `[1, this]`. A command out of time, or whose answer is stopped, is ended with every program it started. |

### Voice and transcription

On Discord (`/voice`) he speaks with the engine he has at your desk, Kokoro, on the processor: as George, unless `KOKORO_VOICE` names another (the one chosen in the desktop app is the desk's alone). Fetch his voice in the desktop app (Settings › Voice), or with `python desktop/scripts/fetch_voice.py`; about 122 MB, once, and he needs no restart. On Linux fetch it with `--dest`, name the folder in `KOKORO_DIR`, and install the system's `espeak-ng` (from the code: it hasn't been tried there). The Docker image has neither the script nor `espeak-ng`, so there he speaks with XTTS alone. Until it is fetched he speaks with XTTS if the `voice` extra is installed and you have agreed to XTTS's licence (`COQUI_TOS_AGREED`, below), and otherwise says what he lacks. What he says is never written to a file that stays.

With `/voice` he comes to the voice channel you are in, and says it there. What several people ask for he says one after another. While he is saying something in one channel, `/voice` from another in the same server doesn't take him away; `/join` does. If you are in none, he says it in the one he is in. He leaves some ten seconds after the last of it; have him stay with `/join`, and he is there until he has had nothing to say for five minutes. Either way he goes once only bots are left.

Where `/join` has him in a voice channel, its own chat is a way to talk with him: mention him there, or send a voice message there in reply to one of his, and he writes his answer and then says it in the channel, for everybody in it. Holding Discord's record button is so your push-to-talk, and nobody listens to the room: he is deaf there. He is asked to keep such an answer to thirty words, typed questions' too. It has to mention him or reply to him, as Discord keeps the rest from him; `/ask` is answered in writing alone there too. In any other channel, and where he only came for `/voice`, he answers as ever; `/leave` ends it.

Where he is in no voice channel, or can't come to yours, he sends what he says as a Discord voice message, the kind with a play button and a waveform. In a server his role needs *Send Voice Messages* for that; without it, it comes as an Ogg Opus file, and as a WAV where Opus isn't installed (it comes with discord.py on Windows; elsewhere it is the system's `libopus0`).

A voice note sent to him is answered in writing, and then with the same words as a voice message: in a direct message, and in a server where his role has *Send Voice Messages* (in the chat of the voice channel he stays in, he says it there instead). He is asked to keep such an answer to thirty words, and the voice comes some five seconds after the writing. Elsewhere than in the chat of the voice channel he stays in, what is typed is answered in writing alone, and so is a clip sent with typed words or a picture, and one you forward. Where he has no voice yet, or Opus isn't installed, a voice note is answered in writing alone too, at the usual length. `DISCORD_VOICE_REPLIES=false` turns it off.

| Variable | Default | Description |
|---|---|---|
| `VOICE_ENGINE` | `kokoro` | What speaks on Discord: `kokoro`, or `xtts`, the `voice` extra's Coqui XTTS, on the graphics card. Anything else refuses to start. |
| `COQUI_TOS_AGREED` | *(unset)* | `1` says that you agree to XTTS's licence, [Coqui's CPML](https://coqui.ai/cpml), for non-commercial use, or have bought another from them. Coqui's own library reads it, before it fetches XTTS (~2 GB, and again in each new container). Unset, he does without XTTS and his log says so: he never agrees for you. Kokoro asks for nothing of the kind. |
| `KOKORO_DIR` | the desktop app's | The folder Kokoro and espeak-ng are in: `%APPDATA%\com.divora.fritz\tts` unless set, or `~/.config/com.divora.fritz/tts` where there is no `%APPDATA%`. |
| `KOKORO_VOICE` | `bm_george` | Which of Kokoro's seven voices: `bm_george`, `bf_emma`, `am_michael`, `am_puck`, `af_heart`, `af_bella` or `af_aoede`. The desk's is chosen in the desktop app. |
| `DISCORD_VOICE_REPLIES` | `true` | Whether a voice note on Discord is answered with a voice message, after the written answer. `false`: in writing alone, at its usual length. What he is asked in the chat of the voice channel he stays in, he says there all the same. |
| `WHISPER_MODEL` | `small` | `tiny` / `base` / `small` / `medium` / `large-v2` / `large-v3`. |
| `WHISPER_DEVICE` | `cpu` | Set `cuda` if a GPU is available. |
| `WHISPER_COMPUTE_TYPE` | `int8` | `int8` (fastest CPU), `float16` (best GPU), `float32` (accurate CPU). |
| `WHISPER_LANGUAGE` | — | Force a language (e.g. `en`), so that a short line is never taken for another. Blank auto-detects, which takes hardly any longer. |
| `WHISPER_BEAM_SIZE` | `5` | Higher is more accurate and slower. |
| `WHISPER_INITIAL_PROMPT` | see `.env.example` | Seeds transcription with context, which helps with proper nouns and domain vocabulary. |
| `WHISPER_VAD_FILTER` | `true` | Voice activity detection: what holds no speech is passed over before Whisper decodes it, so a clip of a quiet room comes back quickly. `false` has Whisper decode every clip. |
| `FFMPEG_PATH` | auto-detected | Override the FFmpeg binary path. |
| `FFPROBE_PATH` | auto-detected | Override the ffprobe binary path. |

### Observability and audit

| Variable | Default | Description |
|---|---|---|
| `METRICS_HOST` | `127.0.0.1` | Interface the metrics/health server binds. Both endpoints are unauthenticated, so the default keeps them off the network. The Docker image sets `0.0.0.0` — Prometheus and the Kubernetes probes cannot reach a loopback listener inside a container. |
| `METRICS_PORT` | `8000` | Port for `/metrics` and `/health`. |
| `LOG_LEVEL` | `INFO` | Root log level. An unrecognised value falls back to `INFO`. Whatever it says, the `discord`, `httpcore` and `telegram` loggers never go below `INFO` (at `DEBUG` they write raw gateway payloads, interaction tokens and response headers), and `httpx`, `primp` and `ddgs` never below `WARNING` (at `INFO` they write every URL fetched, a Telegram bot token or the words of a web search among them). |
| `LOG_FORMAT` | — | Set `json` for single-line JSON records, which is what the container runs on. |
| `AUDIT_LOG_PATH` | `audit.log` | Append-only NDJSON audit log. Captures `/forget`, `/export`, admin-panel mutations, every file-tool write, edit and shell exec, what was relayed and refused (its length, never its words), web chat sign-ins and messages (likewise), desks connecting, Guild Wars 2 keys registered or forgotten (never the key), and how each evening at the cinema ended (how many came and how much was sent, never the film or who). |
| `AUDIT_LOG_MAX_BYTES` | `5242880` | Size-based rotation threshold. There is no "off": `0` or a non-number falls back to the default, because unbounded growth is what this prevents. |
| `AUDIT_LOG_BACKUPS` | `5` | Rotated files kept. Worst case on disk is `(BACKUPS + 1) x MAX_BYTES`. |

### Other surfaces and development

| Variable | Default | Description |
|---|---|---|
| `TELEGRAM_BOT_TOKEN` | — | Enables the Telegram surface (`main_telegram.py`). Opt-in and not covered by CI. It is the same brain, so it cannot run beside `main_discord.py` or `main_local.py` on one `CHROMA_DB_PATH`: whichever starts second refuses (with the exceptions under *run the web surfaces without Discord*). |
| `DISCORD_ERROR_DETAIL` | `0` | Append the exception type and text to user-facing Discord errors. Development only — normally users get butler copy plus a log reference, and the traceback stays in the log. |
| `FRITZ_HOME` | — | One folder for all he keeps: give its whole path, and make it first (one that isn't there is refused). He moves into it as he starts, so every relative path above is in it, from `fritz.db` and `./chroma_store` to `./input` and `audit.log`, wherever he is started from; its `.env` is the only one read. `gw2_store.py`, `merge_identity.py` and `scripts/setup.py` find his things there when it is set for them too. Set it in the environment: in a `.env` it does nothing, and Fritz warns. Unset, his things are in the folder he is started in, and `.env` is looked for beside his code and then in each folder above. |
| `FRITZ_STOP_WITH_STDIN` | `false` | For a program that runs him as its hidden child, as the desktop app does ([plan 19](plans/19-one-installer.md)): `main_discord.py` and `main_local.py` stop, as for Ctrl+C, when their standard input closes. Anywhere else leave it off: a service's standard input is often closed from the start, and he would stop at once. |
| `FRITZ_DOCKER_HOST` | — | What the PC is called from inside his container: `docker-compose.yml` sets it to `host.docker.internal`, and he then calls an Ollama at this PC's own address (`127.0.0.1`, `localhost`, `0.0.0.0`) by that name. Blank in `.env`, he doesn't: for a container that shares the PC's network (`network_mode: host`). |
| `FRITZ_HEARING` | — | Set by the desktop app for the brain it runs, once Settings › Voice has fetched what he hears with: the folder it is in. faster-whisper is looked for there after his own packages, and the `small` model is the one there. Leave it alone elsewhere: `pip install -c requirements.txt -e ".[voice]"` does the same. |
| `FRITZ_WRITE_DIAGRAMS` | `1` | Set `0` to skip writing his graph as Mermaid text (`mister_fritz_diagram.mmd`, which git ignores) when he starts. The tests set it. |

The web chat has its own settings, documented under [Chat UI](#chat-ui).


---

## Identity

Every store — memories, conversation threads, schedules, workspaces, the admin gate — is keyed off a **canonical identity**:

```
<platform>-<immutable id>      discord-123456789   telegram-987654321   web-alice   desktop-nick-pc
```

A dash, never a colon: a colon is illegal in a Windows filename and silently creates an NTFS alternate data stream on write, and identities reach filenames in several places.

The id half is the platform's *immutable* id wherever one exists — a Discord or Telegram snowflake, not a display name. That is the whole point:

- Renaming your Discord account no longer orphans your memories, workspace, schedules and admin rights.
- A Telegram user and a Discord user who happen to share a handle no longer share a keyspace.
- `/forget memories` actually deletes. It used to delete the namespace for the raw name while the write path used a stripped one, so for any username containing punctuation it reported success and removed nothing.

Fritz still addresses you by name — a `user_aliases` table carries the display name alongside the id, and it's what the scheduler uses when a cron job fires hours later with no live user object.

A desk has no account behind it, so its id is the one the desktop app makes from the PC's name; [Desktop companion](#desktop-companion) says how to make a desk yours with `IDENTITY_LINKS`.

### Migrating an existing install

Keys change in five stores, so run the migration **with the bot stopped**, before the first start on this version. Ollama does not need to be running.

```bash
python migrate_identity.py --dry-run
```

Dry run is the default — it reports every distinct key it finds in each store and flags any without a mapping. Note the canonical id for each, then:

```bash
python migrate_identity.py --map divora=discord-123456789 --apply
```

`--apply` writes `identity_migration_<timestamp>.json` *before* touching anything; pass it back via `--reverse` to undo the run exactly. One thing it can't undo: where Fritz has a profile of you under the new id already, the two become one. And where two of the old names are one person, `--reverse` refuses, as it can't tell what was whose. The dry run names the profiles that become one; copy `chroma_store` and `fritz.db` somewhere first. A second `--apply` is a no-op. It refuses to run if any discovered key is unmapped, rather than leaving the stores half-migrated.

Then set `ROOT_USER` to the canonical form in `.env` — **before restarting, or you lose admin commands**. Get your numeric Discord id by enabling Developer Mode and right-clicking your name → Copy User ID.

### Linking an identity you already used

`IDENTITY_LINKS` changes where Fritz looks from its next start, not where things are: what he kept under an alias before it was linked (its memories, its conversation, the relay blocks it placed, its Guild Wars 2 key) stays under it, unread. `/export` on that surface shows only what it matches by the id as typed (the relay's messages, the Guild Wars 2 key), not the memories or the conversation. A `/forget` run from a linked Discord account does remove them, with its schedules, workspace and name, as well as the primary's; a desk or a web login has no `/forget` of its own. `merge_identity.py` moves it, once. Add the link first, stop Fritz, then:

```bash
python merge_identity.py discord-123456789
python merge_identity.py discord-123456789 --apply --backup <a new folder>
```

The first says what it found, in counts, and changes nothing of yours (it takes the lock a brain takes, and opening the memory store may tidy its own files). The second copies the databases and the memory store into the new folder (keep it outside a synced folder), then moves:

- **Memories** keep their vectors (Ollama need not run); the alias's profile becomes yours, or is merged into yours (lists joined, your answers kept where both have one, the interactions added up).
- **Conversations** take your identity's name with the same channel suffix. One never lands on one that holds a conversation: the alias's is kept beside yours, at `<you>#was-<alias>`, where `/forget` and `/export` reach it and nothing reads it. `--alias-conversation-live` does the opposite and sets yours aside at `<thread>#before-<alias>`.
- **Relay blocks** the alias placed, and the relay's resolved sender and recipient, bind as yours. Blocks others placed on the alias stay: the relay resolves both ends.
- **The Guild Wars 2 key** is opened as the alias's and sealed again as yours, with its status and when it was registered; never under a new secret. When you both have one, `--gw2-keep primary` or `--gw2-keep alias` says which stays; the other is deleted here, not revoked at ArenaNet. One filed under either through a link that no longer holds is another person's: it never moves, and it is never deleted to make room.
- **One-off reminders** still to come, set at the desk or on Discord, become yours, so he can list and cancel them.

Schedules made with `/schedule add` and the Discord workspace stay under the Discord id, where those commands look, and `audit.log` is left as it was but for a line about the key. It runs with Fritz stopped (it takes the same lock a brain does), and running it again finishes a run that stopped part way and otherwise does nothing.

### Per-channel threads

`THREADS_PER_CHANNEL=true` gives each identity one thread per channel (`discord-123#456`) instead of one thread everywhere, so a conversation in #general stops bleeding into your DMs. What you ask there with a private `/ask`, or about a message, has a thread of its own as well (`discord-123#456-private`), so that conversation isn't before him when he next answers in front of everybody. What he remembers of you from it is, as from a direct message.

Off by default, because **turning it on branches every existing conversation**: the identity-only thread stays in the database untouched, but new messages start a fresh per-channel thread and the old context is no longer read. Flip it once, deliberately.

`/forget conversation` sweeps the identity thread and every channel thread under it, and cannot catch a sibling that shares a prefix — `discord-1` does not touch `discord-10`.

---

## What forgetting does

`/forget all`, and *Forget everything* in the admin panel, delete a person's memories and profile, conversations, schedules, workspace registration, name, relayed messages, web chat pictures, deck of cards, tries at the day's lock, part in a game that is still on, place on the lists of who may ask for films and whom he calls to one, and Guild Wars 2 key; `/forget memories`, `conversation` and `schedules` one of them. What is worth knowing:

- **What couldn't be deleted is named.** A store that is locked or can't be written is a refusal, never "0 deleted".
- **It stays forgotten.** He notes what is worth remembering of a message after he has answered it. What he was still noting when you asked is dropped, a summary he was writing included. `/forget memories` leaves the conversation, though, and he may sum that up later: `/forget all` is for both.
- **The files follow within a day.** Deleted rows leave their words standing in a database file until something needs the room. So each database that somebody was forgotten from is written afresh at night, or at his next start, and until then somebody who has the files could still read them. Two things that hold none of your words stay longer: numbers worked out from a memory, in Chroma's index, and Chroma's note that an entry was deleted, which for a profile names whose it was.
- **Copies are not reached.** The desktop app copies `fritz.db` before each new version runs, and those keep what they held, until his first start after 30 days. The copies made before he was moved (`before-bringing-1`, `before-link-1`) hold his memories too, and stay until you delete them. The panel names the folders. So do your own backups.
- **On purpose, he keeps** the relay blocks you placed ([below](#direct-message-relay)), files in a workspace, his [sign-in to Plex](#fritz-and-your-plex-server), and the audit log. Its line for a relayed message holds none of the words; the one for a command run in a workspace is the command.

A picture sent in the web chat is deleted once he has answered, without anybody asking.

---

## Web search

What he looks up on the web, whether you asked him to or he saw a need, goes to search engines on the internet, with the words he chose for it: his search is the [ddgs](https://pypi.org/project/ddgs/) package's. Each search goes to Wikipedia, to Grokipedia (xAI's), and to one or more of Brave, DuckDuckGo, Google, Mojeek, Yahoo and Yandex, picked at random. They get the words and your PC's address, and nothing else of you or of the conversation.

He doesn't keep to one of them, because each has times when it gives a program nothing. Nothing is searched for in a turn in which he has read your Gmail, Google Drive, Google Calendar or Guild Wars 2 account.

---

## Direct-message relay

`/tell message` takes a member of the server and your words, and Fritz carries them to that member by DM, exactly as you wrote them and under your name. It is the one feature that makes Fritz message somebody who has not spoken to him, which is why it has a master switch. It is **on by default**; set `RELAY_ENABLED=false` if you do not want it on your server.

**Apps → Tell through Fritz**, on a person's name or picture in a server (right-click it, or tap it on a phone), does the same without their name to type: a form takes your words, and he carries them as `/tell` does, by the same rules. What anyone can see is in the way, as that they are a bot, he says before you write; that they refuse you, neither says.

A recipient gets a DM naming you, your message verbatim, and three buttons: `[Reply]`, `[Not now]` and `[Block sender]`. Replying opens a form, and the answer is carried back to you the same way, so neither of you needs the other's DMs open. **Apps → Block this sender** on the message does the same as the button, and `/relay block` does it by name.

The parts worth knowing before leaving it on:

- **Consent belongs to the recipient, not the sender.** `/relay block @someone` refuses that person, `/relay block-everyone` refuses the whole feature, and a block is resolved at the gate — before anything is sent, and without telling the sender. `/tell` answers the same way whether or not you are blocked, so it cannot be used to detect one.
- **Blocks survive `/forget all`.** Deleting your own data does not re-arm somebody you refused, because a privacy command must not become a safety regression. `/relay forget-blocks` is the explicit way to clear them, and the only way.
- **Bodies are kept, then deleted.** A relayed message is stored so a reply can route back to it, for `RELAY_RETENTION_DAYS` (30 by default). `RELAY_REPLY_WINDOW_MIN` (24h) is how long it stays answerable. Keep retention longer than the window: a message that can still be answered is kept until its window closes, so with the two inverted its words are held for longer than `RELAY_RETENTION_DAYS` says. `validate_config` warns if you invert them.
- **A reply written while he is away is carried when he is back.** It is Discord's own *Reply* that waits so; his button says at once that he isn't there. He carries one that was written in time and no more than a day ago, with the time it was written, and tells whoever wrote a later one that it wasn't carried. He looks each time he logs in, in the 25 DMs that last had a message carried to them, but for no answer to a message whose sender has had him forget it since.
- **What `/forget` and `/export` cover.** Both reach relayed messages you sent or received. Fritz cannot unsend a DM already delivered, and the recipient keeps a text-free anchor so they can still block you; `/forget all` says so rather than implying otherwise.
- **Rate limits are per sender and per recipient.** `RELAY_MAX_PER_SENDER_PER_HOUR` stops one person nagging; `RELAY_MAX_INBOUND_PER_RECIPIENT_PER_HOUR` is the only one that constrains many senders targeting one person.

**The relay tool.** With `RELAY_AGENT_TOOL_ENABLED=true` you can ask in a message, in a server or a DM: "@Fritz, tell Sam I'll be late". Fritz words it and carries it as `/tell` does, through the same limits and blocks, with the same buttons for Sam. It goes under your name, with a footer saying the wording is his, and you get a copy in your DMs. In a server he looks for Sam there; in a DM, in each server you share with him. He sends only to a name you typed in that very message, or to someone you mentioned in it, so a note in his memory or a web page can never choose who hears from you, and "tell her" has him ask whom you mean. Nor can a page choose the words: in a turn in which he has read or searched the web he carries nothing. He tells you what he found, and carries it if you ask for that in your next message, or you send it yourself with `/tell`. A name he only heard in a voice note isn't typed: he asks you to write it. Someone he finds by searching must have it as their username, which nobody else can have; for a nickname, which anyone may borrow, he asks you to mention them or give the username. Two people who answer to the name, or none, and he asks rather than guesses. In a server, if a message is refused or you have reached a limit, he says why in your DMs rather than in the channel. It is off by default, because it lets a model message somebody. It works only from Discord text messages: not `/voice`, reminders, the web chat or the desk.

---

## Guild Wars 2 accounts

With `GW2_ENABLED=true`, anyone can give Fritz their own Guild Wars 2 API key, and nobody else's account is ever touched ([plan 15](plans/15-guild-wars-2.md)). Then Fritz can answer questions about your account: your wallet, your account itself and where your items are, and, for you alone, Trading Post prices and the gem exchange.

- **Where a key goes in.** Only where Fritz knows who is typing: `/gw2 register` opens a form only you see; the desktop app's Settings › About you takes one for the desk's identity (so for you, once the desk is linked to you); and on the host, `python gw2_store.py register <identity>` asks for it without showing it. A key typed into any chat is refused and kept nowhere ([Keys pasted into a chat](#keys-pasted-into-a-chat)).
- **The desk's form** registers, shows and forgets the key as `/gw2 register`, `status` and `forget` do, through the desk's own link to the brain, not as a chat turn: nothing of it reaches the model, the conversation or the desk's card. A key goes only over a private link: to a brain on the same PC, or over `wss://`. The app won't send one anywhere else, and the brain refuses one that comes another way and says to replace it, since it has crossed the network. Anything that forwards a port to the brain's own machine (a port proxy, `ssh -L`, a proxy without TLS) makes every desk look local to the brain, so there it is the app's check that counts. The field is cleared as soon as a key is sent.
- **What is checked.** Fritz asks ArenaNet whose key it is, and takes only an API key with the `account` permission. He names the permissions it lacks that his tools will use (`characters`, `inventories`, `builds`, `progression`, `unlocks`, `wallet`, `tradingpost`) and any it has that he never uses. Permissions are fixed when a key is made, so a key made just for him is the safer one.
- **What is kept.** The key sealed by `GW2_KEY_SECRET` (or Windows' own secret), its last four characters, the account's name and id, and its permissions. Never the key in the clear, and never the half of it ArenaNet's `tokeninfo` calls its id.
- **Deleting it.** `/gw2 forget`, `/forget all` and the host's `forget` delete Fritz's copy, but only deleting the key at account.arena.net/applications revokes it: a backup and the secret could still recover it.
- **The host command** runs beside the brain on the same `fritz.db`, never makes one, and imports nothing that opens Chroma or a model. `status` and `forget` work the same way; `probe` prints the shapes of a few account endpoints (field names and types, never values), for building Fritz's tools.
- **The item list.** ArenaNet's API can't look an item up by name, so the brain keeps every item's name and whether it trades on the Trading Post, in `fritz.db`'s `gw2_items` (about 75,000 rows, a few MB, all of it public). It builds the list on a thread of its own when it starts, while `GW2_ENABLED` is on and somebody has a key, or else when somebody first asks about an item: the first time is about 375 requests over a few minutes, at half the rate the rest of Fritz may use, and it leaves most of ArenaNet's allowance for everyone's own questions. Until then he says the list is still being made. After that, at each start, and whenever somebody asks about an item, it lists again if the game has been updated or a day has passed; asking checks for an update at most once an hour. Then it fetches only new items, and names it fetched a week ago or more, so a renamed item catches up. An item ArenaNet lists but won't give is asked for again at each listing, and one Fritz already had keeps its last name meanwhile. A request ArenaNet doesn't answer in time, or whose connection drops, is asked again after 5 seconds and then 10; only then does the run stop, keeping what it has, and the next ask after ten minutes picks it up. Registering a key never starts it.
- **The achievement list.** The same way, the brain keeps every achievement (its words, tiers, steps and rewards) and the achievement panel's categories and groups, in `fritz.db`'s `gw2_achievements`, `gw2_achievement_categories` and `gw2_achievement_groups` (a few thousand rows, all of it public). It is built beside the item list, or when somebody first asks for a legendary plan: a few dozen requests. It is brought up to date when the game is updated or a day has passed, as the item list is, and after a game update every achievement is fetched again, since an update can change one's steps. One ArenaNet leaves out is asked for once more. The legendary planner reads its collections from it, and asks ArenaNet as well while the list is not complete or lacks one of them. Your achievements are found in it by name before your key is sent, so a name it lacks asks ArenaNet nothing; several of one whole name are each answered.
- **Where Fritz uses it.** Only for you, and only where nobody else reads the answer: a DM, `/ask` unless you turn `private` off, a message you ask him about, a private Telegram chat, the desk, or a reminder that goes only to those. Not in a guild channel, `/voice`, a Telegram group or a reminder posted to a channel (unless `GW2_IN_PUBLIC`), and not in the web chat, whose name is only typed (unless `GW2_WEB_ENABLED`). Where it can't, Fritz is offered no Guild Wars 2 tools and is shown none of your earlier Guild Wars 2 answers, even on the same conversation, and the web chat's page shows none of them either. In private he is shown an answer for the next two messages only, and for an hour at most, which is enough for "and karma?"; for a little after that he is told what you had asked, with any figures left out, not what he answered, and asks Guild Wars 2 again. Reply to such an answer on Discord, though, and he is shown that one as if just given, however old. When you ask about a part of your account, he is told which tool reads it, and his reply waits until he has called it; an answer he gives without one is asked for again before you see it, unless it follows up an answer still in view, of a part you didn't name ("is that more than 10 gold?"), and gives no figure that answer, or you, didn't. After he calls one, his reply waits until it is written whole, and one that gives a sum of coin no tool gave, nor anything said (as "10 silver" for 4 gold, 10 silver), is asked for again too; a sum rounded, or worked out from those given, counts as given. So is one that says a tool failed, gave nothing or is still at work when none said so: nothing goes on between messages. He extracts nothing into his memory of you from those messages, leaves them out of his summaries, and leaves no desk note or reminder during them, nor saves a memory: ask him to remember something once those two messages have passed. Nor does he remember or note anything in reply to a message of his that he can't tell from such an answer, one too old for him to have it before him, say: ask in a message that is no reply.
- **What he can look up.** Each needs its permission, and he says which one your key lacks:
  - your wallet, by the names you use, one or several at once: gold, laurels and badges of honor (`wallet`);
  - a summary: expansions, hours played, fractal level, WvW rank and this week's matchup colour, how many of the 15,000 daily achievement points are left, and the luck you have consumed against the 4,295,450 that gives the most magic find from luck, 300% (`account`, and `progression` for the last few; luck also `unlocks`). ArenaNet gives the luck, not the percentage below the cap;
  - your characters, most played first, with each one's crafting disciplines and levels and the hero points it has spent (`characters`; hero points also `builds`), or one of them with its Super Adventure Box progress: the zones done in each mode, what it has unlocked there and its songs (also `progression`);
  - what one wears now, each piece with its rarity and stats, and what its other equipment templates hold; every equipment template of every character at once, each by how many pieces it has of which rarity and stats ("armor 6 Ascended Viper's"); or one kind of equipment (gathering tools, say) on each of them (`characters`; equipment also `builds` and `inventories`). Asked for them all in a chat, he shows that list itself beneath his reply, as he does a legendary's plan;
  - which of your gear has a stat combination by name (Viper's, Marauder's, Giver's): on each character's equipment templates, in their bags, the bank and the shared inventory slots, or that none has (`inventories`; characters' gear also `characters` and `builds`). He knows what every combination gives, from `gw2_stats.py`'s list, which is ArenaNet's own of 22 December 2026 (a newer one he looks up), and has it before him when Guild Wars 2 and stats are the talk. Asked which gear has one, he is made to look, and asked again if what he looked at doesn't name it. Pieces whose stats ArenaNet doesn't name are counted apart;
  - what one character carries in its bags, the most of each first, or the most of each on every character at once (`characters` and `inventories`);
  - the Wizard's Vault as of your last login (nothing of a day or a week that has since ended), and today's and tomorrow's fractal, End of Dragons and raid-bounty dailies (`progression`; the dailies are public, so he gives them even without it);
  - what you have done today and this week (`progression`): the world bosses killed and those left, the hero's choice chests opened, the time-gated crafts made, the dungeon paths run since the daily reset, this week's raid encounters wing by wing, and what you have bought from the Wizard's Vault shop this season. He says when each reset comes in your time zone (`SCHEDULE_TIMEZONE`), and that the game saves these only now and then, so they can be up to an hour old; when it last saved your account before a reset, he says so rather than show lists from before it. A place ArenaNet can't show is said and the rest stands;
  - mastery points and tracks (`progression`);
  - how much of each collection you have unlocked: dyes, skins, minis, gliders, mail carriers, finishers, outfits, recipes, titles, mounts (by name) and their skins, jade bot and skiff skins, novelties, emotes, homestead decorations (kinds, and how many in all) and glyphs, home nodes and cats (`unlocks`; nodes and cats also `progression`). One ArenaNet has no list of is said, and the rest stand;
  - where an item is, and how many: the bank, material storage, shared inventory slots, your characters' bags and gear, and the legendary armory (`inventories`; bags also `characters`, gear also `builds` and `characters`, the armory also `unlocks`), with the runes, sigils and infusions slotted into what is there. He names any place your key can't open, or ArenaNet couldn't show, rather than leave it out. What is slotted into gear from the legendary armory is named but not counted, since the armory may share that gear between characters; so is a legendary rune, sigil or infusion wherever it is slotted, since the armory lends one to every piece it fills, and it is counted once, in the armory (should ArenaNet fail to list which items the armory can hold just then, each slot is counted instead; should it fail to show your armory, those slotted items are named but counted nowhere, and the answer says the armory went unread). Not searched: the Trading Post's delivery box and your listings, guild banks and the wardrobe;
  - your own Trading Post (`tradingpost`): open buy orders and sell listings, newest first, with what they come to; what you bought or sold in the last 90 days (ArenaNet keeps no more), or the last few days, by item, most coin first, and for sales what you keep after the 15% in fees; and the coin and items waiting in the delivery box. ArenaNet gives these 200 at a time, and he reads up to 1,000, saying so if there are more. Spending is private, so he never shows it to a channel, not even with `GW2_IN_PUBLIC` on;
  - an item's Trading Post prices, the lowest listing and the highest buy order, and what gold buys in gems or gems sell for. These are public, so they need no permission, but he looks them up only for someone with a key.
  - your achievements (`progression`): one by name, with what it asks, your progress and points, and for a collection its steps still to do, named; a category or group of the achievement panel, with how many are done and started, its points and the nearest to done in it; the achievements nearest to done of all (dailies, weeklies and repeatables left out); or your achievement points in all. These are counted as the API counts them, which leaves out some old festival achievements, so the game's panel shows more, and he says so;
  - how far you are from a legendary, or a legendary armor set of a weight: what you hold toward it, what is still to make, in order, what is still to get and roughly its cost at the Trading Post, and the legendary collections still open on the way (`inventories`; the collections also `progression`). The recipes come from `gw2_data/forge.json`, which `scripts/build_gw2_forge.py` builds from the wiki. Asked in a chat, he shows the plan itself beneath his reply, every line as `/gw2 legendary` shows it, so no model can cut it short. Not on the desk, whose bubble holds a few lines (its Guild Wars 2 form shows the plan), nor under a reply that `/voice` speaks or a reminder. He can keep one legendary or set in mind as your goal, and answers for it when you ask how far you are without naming one; the goal goes with your key when you forget it, and `/export` shows it.
- **The `/gw2` commands.** On Discord, the same look-ups as slash commands: `account` (the summary), `characters` (or one, with its Super Adventure Box), `equip` (offers your characters' names as you type; with no name, every character's equipment templates), `masteries`, `vault`, `today`, `unlocks` (a collection, or all of them), `wallet`, `achievements` (one, a category or group, `nearest`, or your points), `find`, `price`, `exchange`, `tradingpost` and `legendary` (offers the legendaries as you type; with no name, your goal), and `goal set` and `goal clear`, for that goal. They answer anywhere, a guild channel too, but only you see the answer unless you choose `share`; then everyone in the channel sees it, a refusal included. An answer only you see has *Show everyone* beneath it in a server, for ten minutes: it posts the answer in the channel with your name on it (of `equip`, what the character wears, and not its other templates). `tradingpost` is the exception: it is only ever shown to you, and has no button. Nor has setting a goal, `equip` with no name, or a name that matches no one character of yours: `equip` has a menu of them there instead, to look at one. Without a usable key they only say how to register one. Each answer is the one the model would be given (every character's equipment templates at up to twice the length), and it goes in pieces of 2,000 characters, Discord's most.
- **When ArenaNet stops taking it.** ArenaNet sometimes refuses a good key for a while, so Fritz tries it again after a minute, ten minutes, an hour, then every six hours, whenever you next ask. He stops using it only after a run of at least five refusals through a day, saying so once, and then again whenever you ask about your account. Asking for its status then puts it to ArenaNet again.

---

## Architecture

```
User (Discord)
    │
    ▼
main_discord.py   ──  slash commands, on_message, streaming handler
                      (main_local.py: the web surfaces alone, no Discord;
                       main_telegram.py: Telegram alone)
    │
    ▼
mister_fritz.py   ──  LangGraph state machine: START → executor → (summarize | END)
    ├─ EXECUTOR   ──  ReAct agent, tool dispatch, token streaming
    │   ├─ get_current_time, roll_dice
    │   ├─ scrape_web, search_web
    │   ├─ search_documents  →  document_engine.py  →  Chroma RAG (the owner's alone, unless they are shared)
    │   ├─ search_memories, save_memory  →  storage.py  →  Chroma KV
    │   ├─ schedule_message, list_my_schedules, cancel_reminder  →  scheduler.py
    │   ├─ create_poll, channel_poll, propose_event, propose_film_night (in a Discord server)  →  discord_polls.py, discord_events.py
    │   ├─ find_to_watch (the owner, and those they name in a server)  →  plex_guests.py  →  plex_client.py
    │   ├─ relay_message (off by default)  →  relay_agent.py
    │   ├─ Gmail, Drive and Calendar, read-only (the owner's alone)  →  google_mcp.py
    │   ├─ Guild Wars 2 (whoever has given a key)  →  gw2_tools.py
    │   ├─ whatever is in skills/ (a calculator, to begin with)
    │   ├─ generate_image    →  image_generator  →  SDXL
    │   ├─ analyze_image     →  Ollama, VISION_MODEL (a closer look: the first four pictures are looked at before the agent runs)
    │   ├─ desk_note (the owner's alone)  →  widgets.py  →  his desk
    │   └─ file tools (with a workspace; execute_command admin only) →  file_tools.py
    │   │                    (a search runs in a process of its own, ended in time: workspace_search.py;
    │   │                    so does a command, with all it starts: programs.py)
    └─ SUMMARIZE  ──  trims at 30+ messages to the newest dozen; the summary of
                      the others is written to Chroma on a background thread,
                      off the critical path
```

Conversations are checkpointed in `fritz.db` (SQLite), one thread for each person,
or for each channel of theirs ([Per-channel threads](#per-channel-threads)). Each
turn the executor replays the newest slice of that transcript that fits
`HISTORY_TOKEN_BUDGET` (default 4096 tokens; once past it, it is cut to three
quarters and then grows again) into the ReAct agent — that is the
short-term memory, and it is the only one the sub-agent has, since it is
compiled without a checkpointer of its own. Of a message longer than a quarter
of that (a text file is in the message it came with), only the beginning and the
end stay once it is cut, a quarter's worth. Anything older is reachable only
through the Chroma memory store, which the summariser writes to: the few
memories nearest to what you said go with your message (at most
`MEMORY_INJECT_MAX_CHARS`), and the agent can search for more — long-term
recall. Set `HISTORY_TOKEN_BUDGET=0` to disable the window and send only the
latest message. A question whose turn failed stays in the conversation, and
he is told that it was never answered, so that the next one isn't taken for a
second of two.

What his tools say in a turn has to fit as well. When it doesn't, the oldest
results are left out of what the model reads, as few as will do
(`MODEL_CONTEXT`; `tokens.py` reckons how long a text is), and a line beneath
his answer says that something may be missing.

What changes from one message to the next goes last. The system prompt is his
character and his tools, the same for a whole conversation; the memories, your
profile and the notes for the turn stand in your own message, above your words
(`mister_fritz.KNOWN_NOTE`). A model takes up again where the prompt first
differs from the last one, so only the end of it is to be read for a message,
and not all of it: some 11,000 tokens with Google and Guild Wars 2. The first
of it is read as he starts, as it is where he is asked in most
(`mister_fritz.read_his_prompt`).

Which file does what:

| Part of him | Modules |
|---|---|
| Discord | `main_discord.py`; `bot_commands.py`, the slash commands; `front_desk.py`, what he says of himself; `discord_*.py`, what he reads of a message, how he answers one and how he is stopped, polls, events, films and film nights, voice channels, his status and the servers he is in |
| The browser and the desk | `admin_panel.py`, the admin panel and the web chat, with `chat_auth.py` for its cookie; `companion_api.py`, the desk's WebSocket, with `companion_protocol.py` (every frame it carries), `companion_bind.py` (a second address) and `companion_tts.py` (sentences for the desk to say); `widgets.py` |
| A turn | `mister_fritz.py`, the graph; `agent_tools.py`, his tools; `file_tools.py`, `programs.py` and `workspace_search.py`, a workspace's; `web_page.py`, a page of the web; `google_mcp.py`; `google_docs.py`, `google_docs_key.py` and `google_docs_write.py`, a Google Doc gone through and marked up; `gw2_*.py`; `plex_client.py`, the Plex server, and `plex_desk.py`, the desk's page on it; `mood_tags.py`; `skills/` |
| His models | `ollama_recovery.py`, how each is asked, and asked again when Ollama's runner crashes; `prewarm.py`, loading them as he starts and letting them go as he stops; `tokens.py`; `image_generator.py` and `image_guard.py`, pictures and what he won't draw |
| His voice and ears | `speech.py`, which voice speaks on Discord; `kokoro_voice.py` and `tts.py`, the two there are; `voice_message.py`; `stt.py`, what he hears; `quiet_spell.py`, which lets go of either after ten quiet minutes |
| What he keeps | `storage.py`, memories; `document_engine.py`, documents; `scheduler.py`, schedules and reminders; `relay_*.py`, the relay; `gw2_store.py` and `secret_box.py`, Guild Wars 2 keys; `plex_keys.py`, his sign-in to Plex, `plex_guests.py`, who may ask him for a film, and `film_nights.py`, the film nights to come and what is being shown; `identity_store.py`, names; `workspace_store.py`; `uploads.py`, the web chat's pictures. `privacy.py` forgets and exports all of it, and `traces.py` clears what a deleted row leaves in a file |
| Running him | `fritz_utils.py`, every setting; `observability.py`, metrics, logs and the audit log; `brain_lock.py`, one brain to a memory store; `lifeline.py`, stopping with the desktop app; `preflight.py`; `setup_steps.py` and `bring_over.py`, setting him up, which the desktop app runs too |
| The cinema | `cinema/`, a program of its own that has nothing of his in it, run by the desktop app in a box; `cinema_line.py`, his side of the talk with it; `cinema_films.py`, a film made ready and shown there; `discord_cinema.py`, an evening opened and ended from Discord; `discord_sign_in.py`, which has Discord say who came to its door; `film_offer.py`, what of a title it can show |

---

## Testing

```bash
pip install -c requirements.txt -e ".[dev]"
pytest tests/ -v --cov=. --cov-report=term-missing
```

No test needs Ollama or a Discord login: the model is scripted, and Discord is
stood in for. Nearly every module has a file of its own, `tests/test_<module>.py`,
and what several of them do together has others: forgetting while a turn is under
way, what stays in his prompt, the sandbox commands run in, pictures, `/tell` and
its buttons. Some hold what isn't Python: the workflows, the packaging, the
desktop app's 3D model and this README, whose settings, commands and jobs are
checked against the code (`tests/test_docs_match_the_code.py`).

CI asks for two things more of a push: that the tests cover 60% of the code
(`--cov-fail-under=60`), and that `ruff check .` finds nothing.

### Does the model use its tools?

The tests script the model, so they cannot show what the real one does with a
question. `scripts/probe_tools.py` can: it puts a set of messages, most about a
Guild Wars 2 account, through the brain's real turn on the code's default
model (gemma4-fritz, or `--model`), with ArenaNet answered from a made-up account, and
judges each one. Did it call the tool that reads what was asked, as it should?
Is every figure in the reply, and in what was shown while it was written, one a
tool gave, and every sum of coin whole ("10 silver" is not "4 gold, 10 silver")?
Are the names it should give there, one or many? And is an ordinary message left
alone? Did he say a tool had failed that hadn't? A figure he worked out (a sum, or "1.2 million") counts as one no tool
gave, so look at those it lists.

```bash
python scripts/probe_tools.py --runs 3 --out probe.jsonl
python scripts/probe_tools.py --summarize probe.jsonl
```

It runs on a temporary copy of the tracked files (no `.env`, no databases) and
sends nothing anywhere but to Ollama. It needs the model, so CI runs it only on
a scripted one (`--fake`, tests/test_probe_tools.py).

### What does he cost this PC?

Mostly what Ollama keeps. `scripts/ollama_costs.py` reads the logs Ollama
writes and says, for each model, how many tokens of your prompts it had to read
and how long that took, how many it read again from the start, and the most RAM
it held for old prompts at one moment, beside the most it may:

```bash
python scripts/ollama_costs.py
python scripts/ollama_costs.py --since 2026-12-24T09:30
```

It asks Ollama nothing, needs nothing installed, and prints counts, times and
the models' names, never a line of the log. On Windows,
`desktop\scripts\memory.ps1` says what the desktop app, the brain and Ollama
hold of the PC's memory now, process by process:

```powershell
powershell -ExecutionPolicy Bypass -File desktop\scripts\memory.ps1
```

### What GitHub runs

`.github/workflows/ci.yml` runs on pushes to `master` (or `main`, which it also
lists), on every pull request,
on a nightly `schedule`, and on `workflow_dispatch` — not on every push to
every branch, which is what this said before.

Six jobs. For the Python ones, which dependency set each installs is the point:

| Job | Installs | Runs on |
|---|---|---|
| `core + dev` | `pip install -c requirements.txt -e ".[dev]"` — pyproject's floors constrained to the lock, so the job tests the versions the image ships | pushes, pull requests, nightly, manual |
| `all extras (CPU wheels)` | `-e ".[all]"` UNCONSTRAINED, so the declared floors resolve freely | nightly, manual |
| `the image builds, and its entrypoint boots` | the Dockerfile, then `docker run <image> --preflight` | nightly, manual |
| `the brain's tests on Windows` | as `core + dev`, on Windows, where he is installed: the parts of him that differ there are tested nowhere else | nightly, manual |
| `advisories against what he ships` | nothing: it asks [OSV](https://osv.dev) about every package version pinned here, and fails on an advisory nobody has looked at. Its public log says how many; `python scripts/check_advisories.py` says which | nightly, manual |
| `the desktop app (Windows)` | `desktop/`'s locked pnpm packages and Rust 1.89, its MSRV: the pages' tests and build, then the shell's check and tests ([desktop/README.md](desktop/README.md#test)) | pushes, pull requests, nightly, manual |

The split is deliberate. Resolving the floors freely is how you find out that a
bare floor has drifted to a package you do not ship — which is exactly what
happened with `unstructured>=0.18`, and it made the push path red for four days
before anyone looked. So the drift signal lives in the nightly job, where it
blocks nobody, and the gating job installs what ships.

The Windows installer has a workflow of its own, `.github/workflows/installer.yml`,
by hand or on a `desktop-v*` tag: it builds one, installs, runs, upgrades and
uninstalls it, and for a tag drafts the release, which nobody sees until you
publish it ([desktop/README.md](desktop/README.md) says how).

`--preflight` is the image's boot check: the real `ENTRYPOINT`, doing
everything a boot does except connecting to Discord — validate_config, the
few modules a boot never reaches, every slash command built onto a tree, the
nltk corpora the Dockerfile bakes, a small file of each kind he reads, and the
metrics server probed in-process for `/health`, `/metrics` and a 404. It exits non-zero with a diagnosis, and you
can run it against any build:

```bash
docker run --rm -e DISCORD_BOT_TOKEN=placeholder \
  -e ROOT_USER=discord-000000000000000000 misterfritz:ci --preflight
```

---

## Observability

The bot exposes a metrics server on port `8000` (configurable via `METRICS_PORT`), bound to `127.0.0.1`:

| Endpoint | Description |
|---|---|
| `GET :8000/health` | JSON: `status`, how long he has been up (`uptime_sec`), `discord_messages` and `total_errors` |
| `GET :8000/metrics` | Prometheus text format |

> Both endpoints are unauthenticated, which is why the listener binds localhost by default — it used to bind every interface with no way to change it. Nothing anybody wrote is in there, but it is a readable map of what the bot is doing and how often it fails. Set `METRICS_HOST` only where something off-host has to reach them; the Docker image already sets `0.0.0.0`, because Prometheus scrapes across the compose network and the Kubernetes probes reach `/health` on the pod IP, neither of which can see a listener inside the container's loopback.

### Keys pasted into a chat

A Guild Wars 2 API key, or one of ArenaNet's subtokens, pasted into any chat is answered with a refusal and kept nowhere. That covers a Discord message or DM, one you ask him about, a relayed reply, `/tell`, `/schedule add`, `/ask`, `/voice`, Telegram, the web chat and the desk. No turn runs, so nothing is checkpointed, remembered, relayed, scheduled or shown on the desk, and Fritz asks for the key to be deleted at account.arena.net/applications. In a guild channel he also deletes a message to him that holds one, when he has Manage Messages and the key is whole, and says whether he did; one you only ask him about he leaves where it is, and tells you that whoever wrote it should delete it. One in a message you reply to he leaves unread, and answers what you say. For a key of your own on Discord, while `GW2_ENABLED` is on, he points at `/gw2 register`, the private way to give him one.

Every log record, whichever library made it, has such keys and every JSON Web Token masked as `[redacted]` before any handler sees it, and discord.py logs through the root handler like everything else.

### Available Prometheus metrics

| Metric | Type | Labels |
|---|---|---|
| `misterfritz_discord_messages_total` | Counter | — |
| `misterfritz_tool_calls_total` | Counter | `tool` |
| `misterfritz_errors_total` | Counter | `operation` |
| `misterfritz_request_duration_seconds` | Histogram | `operation` |
| `misterfritz_uptime_seconds` | Gauge | — |

The compose stack in `docker-compose.yml` includes Prometheus, and Grafana with Prometheus set up as its data source. It brings no dashboard: the one in this repository, `local-sim/grafana/dashboards/misterfritz.json`, is [the simulation's](#local-devops-simulation), which compares two versions.

---

## Admin panel

Set `ADMIN_PANEL_PASSWORD` in `.env` and the bot will start an HTML admin panel at `http://127.0.0.1:8001/` (port configurable via `ADMIN_PANEL_PORT`). It's bound to localhost — for remote access, SSH-forward the port instead of exposing it.

Auth is HTTP Basic; any username works, only the password matters. Pages:

| Path | Purpose |
|---|---|
| `/` | Bot version, uptime, counters, error breakdown, latency summary |
| `/users` | Everybody with a name on record, a schedule or a workspace, and counts of memories / schedules / workspace. Who has memories and none of those isn't listed |
| `/users/<id>` | Per-user detail page — memories, schedules, conversation checkpoint count |
| `/schedules` | All scheduled tasks across all users |
| `/documents` | Files in `DOC_FOLDER` with sizes and modified times, and whether he has read each: one of a kind he doesn't read, one that is too large and a scan with no text in it say so. A new one can be put there from your browser |
| `/health` | JSON, and more than `:8000/health` gives: every counter, the errors by kind and the last one, and how long each thing takes on average |

Mutating actions (POST-only, JS-confirmed in the UI):
- **Start a new conversation** (user detail page) — runs the same op as `/forget conversation`: what was said is deleted, and what he remembers of them stays.
- **Forget everything about a user** (user detail page) — runs the same op as `/forget all`.
- **Disable workspace** (user detail page) — drops the registration; files on disk are kept.
- **Cancel** (next to each row on `/schedules`) — bypasses ownership check since an admin is acting.
- **Re-index** (next to each row on `/documents`) — re-enqueues the file for ingestion.
- **Upload** (on `/documents`) puts a file in `DOC_FOLDER`; one of that name is replaced only if you tick *In place of the one of that name*.

What the panel can't read, a locked database say, it names as unread; it never shows it as though there were none.

Every mutating action writes a line to `AUDIT_LOG_PATH` with the Basic-auth username, the target, and the result.

If `ADMIN_PANEL_PASSWORD` is unset the panel doesn't start at all.

---

## Chat UI

Talk to Fritz from a browser at **`http://127.0.0.1:8001/chat`** — no Discord required. It runs on the same server as the admin panel, but with its own identity model: a shared password plus a cookie-carried username.

### Getting in

Set `CHAT_PASSWORD` in his `.env` and start him again; or, where the desktop app runs him, turn on *The web chat* in its Settings › Documents & data, which makes a password and copies it as it opens the page. Until then `/chat` says that it is off. Then open `/chat`, enter the password and pick a username, start chatting.

Your web identity is **separate from your Discord one**: signing in as `alice` gives you `web-alice`, which is a different key from `discord-123456789` no matter what name that account happens to use. Earlier versions shared one thread across both surfaces by matching on the username — that is exactly how a chat session could read and overwrite the Discord conversation of whoever owned that name.

To deliberately join them, link the identities:

```
IDENTITY_LINKS=web-alice=discord-123456789
```

That links the whole identity, not just the thread: the browser shares your memories, and with `THREADS_PER_CHANNEL` off (the default) your Discord conversation too, so a topic you start in Discord can genuinely be continued there. Schedules and a workspace are Discord's alone; the web chat has neither.

> **Trust model.** `CHAT_PASSWORD` is the perimeter ("may you be here at all"); the username is only namespacing ("whose memories and conversation"). Anyone holding the password can still claim any name and read that person's chat history — set `CHAT_ALLOWED_USERS` to narrow it. It's meant for "you and your friends on a port-forwarded local network," not the public internet. If you need real per-user auth, keep the port bound to localhost (the default) and tunnel over SSH.

The identity cookie is HMAC-signed (so it can't be tampered to impersonate another user mid-session), `httponly`, `SameSite=Lax`, and rolls forward a 30-day expiry on every visit. Changing `CHAT_PASSWORD` signs everybody out, taking it away closes the chat to everybody, and a name taken off `CHAT_ALLOWED_USERS` is out at once: each counts from his next start. The signing secret comes from `CHAT_COOKIE_SECRET`; if unset, one is generated and saved to `.chat_cookie_secret` (gitignored) on first boot.

### What it does

| Feature | Notes |
|---|---|
| **Streaming responses** | Fritz's reply appears token-by-token via Server-Sent Events (delta frames), with a blinking cursor while he writes. A `reset` frame clears the bubble when he starts a fresh answer — e.g. after narrating, calling a tool, and beginning again. |
| **Markdown rendering** | Code blocks, tables, lists, bold/italic all render. Markdown is finalised when the response completes. |
| **Tool progress** | Ephemeral italic lines in Fritz's voice ("🌐 Making enquiries further afield.", "🗝️ Consulting my notes on you.") show what he is doing, then vanish when the answer lands. |
| **Conversation history** | The page hydrates with your last 40 messages on load, so a refresh doesn't lose context. They are the last you and he said, those he has since summed up for himself among them. |
| **New conversation** | A header button deletes what was said in this thread, for good, once you have confirmed it. Your memories and schedules are untouched. If this name is linked to your Discord identity and `THREADS_PER_CHANNEL` is off, the thread is your Discord conversation too. |
| **Image analysis** | Drag an image anywhere onto the chat, or press ✧ beside the message box, then send a message — Fritz analyses it with the vision model. |
| **Inline images** | Images Fritz generates render directly in his reply bubble. |
| **Document upload** | **Not on this surface.** It lives on the admin panel's Documents page (`POST /documents/upload`) behind `ADMIN_PANEL_PASSWORD` — `DOC_FOLDER` holds the owner's documents, and everybody's RAG answers once they are shared, so a privilege decision cannot be made from a name the user chose for themselves at the chat login. |

The chat requires JavaScript. The old synchronous `POST /chat/send` fallback was removed: it was a second copy of the render wiring that had already drifted from the streaming path, and nothing proved a real no-JS browser worked through it.

### Configuration

| Variable | Default | Description |
|---|---|---|
| `CHAT_PASSWORD` | **none** | Shared password required at `/chat/login`. **No default and no fallback to `ADMIN_PANEL_PASSWORD`** — giving someone chat access must never hand them the panel's secret. Until you set this, the chat is off. |
| `CHAT_ALLOWED_USERS` | empty (any) | Comma-separated allowlist of usernames that may be claimed at login. The password decides *whether* you may be here; the username decides *whose* memories and thread you get, so anyone past the password can still type someone else's name. Set this to narrow that. |
| `CHAT_COOKIE_SECURE` | `false` | Mark the identity cookie `Secure`. Leave off when reaching the panel over plain http through an SSH tunnel — `Secure` would silently break login there. |
| `CHAT_CODE_HIGHLIGHT` | `true` | Syntax-highlight fenced code blocks via Pygments. Degrades to plain `<pre><code>` if Pygments is unavailable. |
| `CHAT_COOKIE_SECRET` | auto-generated | HMAC secret for the identity cookie, which is signed with it and `CHAT_PASSWORD` together. Set this explicitly if you run multiple instances or want stable cookies across redeploys. |
| `CHAT_IMAGE_UPLOAD_MAX_BYTES` | `10485760` (10 MB) | Max size for an uploaded image. |
| `CHAT_DOC_UPLOAD_MAX_BYTES` | `10485760` (10 MB) | Max size for an admin document upload (on the admin panel, not here). |

Image uploads accept JPEG / PNG / WEBP / GIF only. Document uploads accept the same extensions as the RAG engine (`.pdf`, `.docx`, `.xlsx`, `.csv`, `.txt`, `.md`). Every chat turn and every upload is written to `AUDIT_LOG_PATH` (`chat_message`, `chat_upload_image`, `admin_upload_document`, `chat_forget_conversation`, `chat_login`/`chat_logout` events).

### Remote access

Bound to `127.0.0.1` like the admin panel. To reach it from another machine, SSH-forward the port rather than exposing it:

```bash
ssh -L 8001:127.0.0.1:8001 you@your-bot-host
# then open http://127.0.0.1:8001/chat locally
```

## Desktop companion

Fritz has a body for the Windows desktop: a small figure who stands on your screen, is asked from a prompt (Ctrl+Alt+F, a double-click on him, or *Ask Fritz…* in his menu) and answers in a bubble over his head. He wears a body of his own, an eldritch butler with glyphs for a face, built by scripts and shipped with the app, unless you give him a VRM model of yours ([His body](desktop/README.md#his-body)). It is an app of its own, in [`desktop/`](desktop/README.md), which talks to this brain over one WebSocket, `/companion`. [Plan 14](plans/14-desktop-companion.md) is the design. Typed and spoken questions work today, and he answers a spoken one aloud (see [Talking to him](#talking-to-him)). His study is drawn behind your desktop's icons, in place of your wallpaper: a dark library with the real sky in its window and candles that are lit while he has his brain, or, if you like it quieter, a soft light in your colour mood with his circle around him, or an orrery, with him where the Sun would be and the hours, the planets and the year round him. The clock, the weather, his desk, and your agenda and inbox (with Google on) are on each of them (on by default; Settings › Appearance has all three, and turns it off: [desktop/README.md](desktop/README.md#the-study-scene)).

### Turning it on

`/companion` is served by the admin panel's web server, so the panel must be on as well:

```dotenv
ADMIN_PANEL_PASSWORD=...
COMPANION_ENABLED=true
# python -c "import secrets; print(secrets.token_urlsafe(32))"
COMPANION_TOKEN=...
```

Run the brain natively, as `python main_local.py` (no Discord) or `python main_discord.py`, then [install](#install) or build the app ([desktop/README.md](desktop/README.md)), choose *One I run myself* if it asks where his brain runs, paste that token into its Settings › Brain, as *His brain's access code*, and press *Connect*. The app looks for the brain at `ws://127.0.0.1:8001/companion`; if you have changed `ADMIN_PANEL_PORT`, change *Where his brain is*, just above the code, to match.

Two ways of running the brain cannot serve the desk today: `main_telegram.py` never starts the web server, and the Docker Compose bot (Option B) publishes no port for it and listens on its container's own loopback. For a desk on another PC, see [From another PC](#from-another-pc).

### Talking to him

Hold push-to-talk (Ctrl+Alt+V) and speak, and the brain hears you with the same Whisper speech to text a Discord voice note goes through (faster-whisper, set by the `WHISPER_*` settings). It needs faster-whisper installed in the brain's environment, `pip install -c requirements.txt -e ".[voice]"` or just `pip install -c requirements.txt faster-whisper` (about 48 MiB, no torch); until it is, the brain's welcome doesn't offer `audio-in`, so the desk keeps the microphone shut and says to type instead. For the brain the installed app runs, Settings › Voice › *Let him hear you* fetches it with its model. The first clip loads the Whisper model, downloading it first if it isn't cached (`small` is about 464 MiB from Hugging Face), so that one takes a while; later ones are heard in a second or two on the CPU. After ten quiet minutes he lets go of its weights, and the next clip has them read again, in under a second.

What you said is answered as a spoken question (he keeps a spoken answer short), in the bubble as a typed one is, with what the brain heard (`stt`) in quotes over it. With `COMPANION_TTS=local` (the default) the brain sends the answer for the desk to say aloud as well, a sentence at a time as it is written, so he starts speaking before he has finished thinking; a typed question's answer is spoken only with *Read typed answers aloud* on, in Settings › Voice (off at first). It sends them only to a desk that says it voices text itself: the desktop app does once his voice is fetched (Settings › Voice, about 122 MB, or `python desktop\scripts\fetch_voice.py` from the repo; [desktop/README.md](desktop/README.md#his-voice)), from the next answer after a fetch in Settings. Pressing push-to-talk, asking him something, or the link dropping stops him mid-sentence. A clip with no speech in it, or one Whisper couldn't make out, is said in the bubble instead. Esc, before you let go, throws away what you were saying, and nothing is sent. He takes in 30 seconds at once: the bubble counts the last five, and says when that is all he took in. It says when he can hardly hear you, too, while you speak; *Try it* in Settings › Voice shows how loudly he does, and *Your microphone* there chooses which one he hears you with. Only how long a clip was is logged, never what was said (the words reach the log only at `LOG_LEVEL=DEBUG`), and its WAV is deleted once heard.

His answers at the desk, typed or spoken, are asked to begin with a mood tag, one of `[mood:dry]`, `[mood:pleased]`, `[mood:alarmed]` and `[mood:weary]`. The tag never reaches you: it is taken off the bubble's words, what he says aloud and what is kept of the conversation, and the desk is told the mood on its own. A tag at the start of a reply anywhere else (Discord, the web chat) is taken off too, though only the desk's questions ask for one. His face shows it while the reply is up ([desktop/README.md](desktop/README.md#his-face)).

### Widgets

A desktop app that asks for widgets is fed them by the brain over the same socket, worked out by plain Python, never the model: the **clock** (the brain's time in `SCHEDULE_TIMEZONE`, to the millisecond, each minute; the app keeps it between and turns the minutes itself), the **weather** (now and today at `WEATHER_LATITUDE` and `WEATHER_LONGITUDE`, from Open-Meteo, each quarter hour, however many desks ask; with it, for the study scene's own sky, the cloud, and the place to the nearest degree and no nearer; and the next hours' temperature, chance of rain and code, for the card's sentence and its drawing, and seven days', for the card opened), and **his desk** (the last question and answer at a desk of yours, cut short, his answer as plain text without its Markdown, with his mood for it, sent again after each turn that ends whole, and the note he leaves himself there; for the card opened, up to a thousand characters of that answer, line by line, and the three exchanges before it); and, to your own desks alone (`ROOT_USER`, which a desk linked to you is) with Google on ([Google, read-only, yours alone](#google-read-only-yours-alone)), **your agenda** (the rest of today on your primary calendar, from now to midnight in `SCHEDULE_TIMEZONE`: its first five events, each title cut to 80 characters; for the card opened, the rest of today's and the six days' after it, 25 in all at most) every five minutes and **your inbox** (how many unread mails are in it, counted to 25, and the newest three subjects; for the card opened, who the newest ten are from, about what and when) every two. Three more are fed only while their cards are on, and each is off at first (plan 28, F14): **his bells** (the next reminder or schedule of yours, wherever it is to come, and the last that came, both cut to a line, sent as either changes; the last is in memory only, and goes when you press one of its buttons on Discord), **the omen** (the day's card out of his old deck, the one `/oracle` deals you on Discord if the desk is linked to you there, with a small picture of it, at midnight) and **Tyria** (how many of the day's Wizard's Vault objectives are done, whether its reward is claimed, and when the game's day ends; the same of the week's; each one's objectives, by name, how far each is and whether it is claimed, for the card opened; and what kind each item in your legendary armory there is, a greatsword or a ring and never which, for its gold mark on a shelf of his study). For that last he looks at your Guild Wars 2 account by himself, which he does for nothing else: every fifteen minutes while a desk of yours has the card on, three small requests with your key (it needs `progression`), and no more of those once there is nothing left to claim of the day or the week, until one of the two begins anew (the week's on Monday at 07:30 UTC); and once an hour another for the armory, if the key has `inventories` and `unlocks`. Those exchanges and the note are kept in memory only, so they start empty when the brain does, and they go when your conversation is forgotten (`/forget conversation` or `/forget all` on Discord, or *Forget everything about …* in the admin panel; the web chat's *New conversation* leaves them). **His note** is his to write with `desk_note`, a tool he is offered only on your turns as the owner (`ROOT_USER`, which a desk or a web chat linked to you is), wherever you are talking to him, and only by a brain set to serve desks (`COMPANION_ENABLED` with its `COMPANION_TOKEN`, and the admin panel, which serves them, on with its `ADMIN_PANEL_PASSWORD`; the settings are all it goes by, so `main_telegram.py` and the Docker Compose bot, which serve no desk, offer it too if your `.env` has them): one line of plain text, cut to 80 characters, shown with the time he left it, sent at once to every desk of yours; a new note replaces it and an empty one takes it away. He sees the note he left on each of your turns, so he can change it or take it away, and on nobody else's. The weather reaches the network by itself, and only for the place and the units, and so does Tyria, with your key (the agenda and the inbox are read from Google as his Google tools read it); it comes with how long it holds (30 minutes from its fetch), a failed fetch of it is logged once and tried again two minutes later, and a desk going away never cuts off a fetch others are waiting on. The agenda and the inbox hold for twice their cadence (the agenda to midnight at most), and each says when it was read, which a look that fails doesn't change. The desktop app asks for the widgets it draws while its study scene is on (all but those you hide in its Settings › Layout; the clock always, as the others go by its time, and the weather while the room's window shows it or the orrery's sun goes by it), and none while it is off, so the brain then fetches no weather and reads none of your Google for it (on a desk not yours, or with Google off, the brain feeds it neither the agenda nor the inbox, and it feeds none the weather while `WEATHER_LATITUDE` and `WEATHER_LONGITUDE` are both empty, nor Tyria without `GW2_ENABLED`, and answers each ask with the ones it feeds, so the app lets go of any other it had), and shows them as widgets on its study scene, on your primary monitor, where you put them in its Settings › Layout ([desktop/README.md](desktop/README.md#the-study-scene)), and in the scenes called *Quiet* and *Orrery* each lit thread from him is a widget that is fresh. A reminder you set with `/schedule` (or ask Fritz for on Discord) comes to every desk connected as you, as well as to its channel, when it fires: a desk linked to your Discord identity (`IDENTITY_LINKS`) is you. The app shows each in his bubble, and never says it aloud ([desktop/README.md](desktop/README.md)).

### Reminders at the desk

Ask him at the desktop app to remind you of something ("in half an hour", "at 3", "tomorrow at 9", "on Friday at 9") and it shows in his bubble there when the time comes, with Discord or without, whichever way the brain runs.

- **He writes the words as he sets it**, and they are shown as he wrote them. Nothing is looked up when it fires and no model runs, so it is on time even while he is answering something else or Ollama is off.
- **The time is worked out in code**, in `SCHEDULE_TIMEZONE` or by the clock of a place you name, and he tells you the day and the time it is set for.
- **It waits for you.** It is kept in `fritz.db` until his bubble has shown it on a desk of yours (sent it, for an app from before this), so a restart loses none. One that falls due while the brain is off, the PC asleep or the app closed, or that he was holding back when you closed him, comes once it can, and says when it was for.
- **Ask him what is set, or to cancel one.** They are also in `/schedule list` if the desk is linked to your Discord identity, on the admin panel's *Schedules*, and in `/export`; `/forget schedules` removes them. They don't count toward `MAX_SCHEDULES_PER_USER`.
- **It comes once.** Reminders that repeat are still made with `/schedule add` on Discord.
- **Stopping him doesn't unset it.** If you stop him, or ask something else, just after he set one, it stays set, and he knows of it when you ask next. You are told as well: after *Never mind* his bubble says so, and if you asked something else it is in *What he said*. On Discord the reply he had begun ends with it, as it does in the web chat once the page is loaded again. That goes for whatever else he had done by then: a file changed, a message carried, a poll put up.
- **When he won't.** Not in a turn that has read your mail, files or diary, nor while Guild Wars 2 is in the conversation: what is kept is listed where those are not. Ask again in a message of its own.

### Who the desk is

A desk is an identity of its own, `desktop-<its id>`. The app makes the id from the PC's name as Windows gives it to programs (`%COMPUTERNAME%`, which Windows cuts to 15 characters): lower case, only the letters a-z and the digits kept, each run of anything else one dash, none at either end (`desk` if nothing is left). So a PC called `NICK_PC` is `desktop-nick-pc`, and one called `DESKTOP-7G2K9QF` (the kind of name Windows gives) is `desktop-desktop-7g2k9qf`. While he is connected, Settings › Brain shows the whole identity first under *Who he is to it*: copy it from there rather than working it out. Until you say otherwise, that is all Fritz knows of the desk: what he learns there he keeps under that identity, and he calls you by the PC's name.

To be yourself at the desk, link it to your own identity in `.env`, then restart the brain:

```dotenv
IDENTITY_LINKS=desktop-nick-pc=discord-123456789012345678
```

The desk goes on the left, copied as Settings › Brain shows it (*Who he is to it*, under *Advanced*); your identity goes on the right (if you are the owner, what `ROOT_USER` is). Every link goes on the one line, separated by commas: a second `IDENTITY_LINKS` line replaces the first. As it starts, the brain says what it read, and warns about a link that can never work (a wrong case, a PC's name pasted as Windows shows it, a username where a Discord id belongs, a pair written backwards). When the desk connects, it logs which identity the desk is:

```
IDENTITY_LINKS: read as desktop-nick-pc=discord-123456789012345678 (ROOT_USER).
companion: desktop-nick-pc connected as discord-123456789012345678 (linked by IDENTITY_LINKS)
```

That row then shows your identity in place of the desk's. When a desk connects as itself while other desks are linked, its line in the log names them, which is how a link copied from an example shows itself.

What the link does, and what it does not:

- **What he remembers of you follows you.** What Fritz remembers from Discord he knows at the desk, and what he learns at the desk he knows on Discord: the facts he keeps, summaries of past conversations, and what he knows of you as a person (your interests and dislikes, how you like to be spoken to). He calls you by the name last recorded for that identity, normally your Discord name; any other account linked to you that has a name of its own (a web login, a Telegram account, a second Discord account) can put its name there in its place, and the desk never does. With no name recorded (on a brain that has only ever run `main_local.py`, say, or after `/forget all`), he uses what follows the dash in your identity: for a Discord one, its number.
- **The conversation does not.** The desk always has a thread of its own (`<identity>#desktop`), whatever `THREADS_PER_CHANNEL` says. What was said on one surface reaches the other only as what he remembered of it. Two desks linked to one identity share one desk conversation.
- **No files or commands at the desk.** A desk turn has the tools every conversation has (the time, the web, his memories, pictures where he can make them, dice, and any skills installed) and no others, but for the document store (at a desk linked to you, the owner, or at any once `DOCUMENTS_SHARED` is on), reminders that show at the desk ([Reminders at the desk](#reminders-at-the-desk)), `desk_note` at a desk linked to you, the owner (see [Widgets](#widgets)), your Google's read-only tools once they are on ([Google, read-only, yours alone](#google-read-only-yours-alone)), and the Guild Wars 2 tools at a desk whose identity has a key ([Guild Wars 2 accounts](#guild-wars-2-accounts)): no workspace, no `execute_command`, no schedules that repeat, whoever the desk is linked to. Those you make on Discord do come to a desk linked to you (see [Widgets](#widgets)).
- **`/forget` covers it.** `/forget conversation` and `/forget all` from Discord, and *Forget everything about …* on your page in the admin panel, clear the desk's conversation with the rest. At the desk, *Start a new conversation*, in Settings › About you, clears its own alone. It has no way to have him forget more than that, or to export.
- **What an unlinked desk learned stays behind.** A link changes where the desk reads and writes; it moves nothing. Memories and conversation from before the link stay under `desktop-<id>`, unread, and nothing reaches them while the link stands, until [`merge_identity.py`](#linking-an-identity-you-already-used) moves them. If you mean to link a desk, link it before you use it.

In the admin panel the desk keeps a row of its own on *Users*, under the PC's name, marked *treated as* the identity it is linked to. Its memories are counted on that identity's row, and nothing can be forgotten from its own page.

> **What the token is worth.** `COMPANION_TOKEN` is the only gate on `/companion`, and a desk's id is whatever the app says it is, so whoever holds the token can be any desk. A desk linked to you is you: your memories and profile (read and written through Fritz), your name, your desk conversation. With Google on, that includes your mail, files and diary, read through Fritz; with a Guild Wars 2 key registered, your wallet, characters, bank and the rest of your account, read through his GW2 tools. Nothing admin-only is reachable from a desk today, but anything of that kind added later would follow the link. Keep the token as you would a password. `/companion` is served on `127.0.0.1`, and on one more address only if you name it ([From another PC](#from-another-pc)).

### From another PC

A desk on another PC reaches the brain over [Tailscale](https://tailscale.com). Name this PC's Tailscale address in `.env`, and the brain listens there too, on `ADMIN_PANEL_PORT`, for `/companion` alone:

```dotenv
# This PC's Tailscale address: tailscale ip -4
COMPANION_BIND=100.101.102.103
```

On the other PC, Settings › Brain takes `ws://100.101.102.103:8001/companion` and the same `COMPANION_TOKEN`, as *His brain's access code*. The panel and the web chat stay on `127.0.0.1`, and so does `/companion` for a desk on this PC; anything else asked on the Tailscale address is a 404.

- **One IP address,** written plainly (no brackets, port or zone). The brain refuses a host name, or an address meaning every interface. It warns about an address outside Tailscale's ranges (`100.64.0.0/10`, `fd7a:115c:a1e0::/48`): anyone who can reach that address can try the token, and nothing on the way encrypts it.
- **It comes and goes with Tailscale.** The address is on this PC only while Tailscale is connected and signed in (at boot, before anyone signs in, only with Tailscale's *Unattended mode*). While it isn't there the brain says so once and tries again every 30 seconds; when it goes, the brain stops listening there, and listens again once it's back. A desk on this PC is served throughout.
- **The firewall.** Tailscale's own rule lets its address in, so Windows shouldn't ask. If it does, allow it on Private networks only, and never cancel the prompt: a cancel writes a block rule, which beats any allow.
- **The tailnet.** Tailscale's default policy lets every device reach every port of every other. A grant letting only the desk's PC reach `tcp:8001` on the brain's narrows that; it is a tailnet setting, yours to make in Tailscale's admin console.
- **Each desk is someone.** The other PC's desk is `desktop-<its PC's name>`, as above, until you link it too. `COMPANION_MAX_CLIENTS` counts every desk, wherever it connects.
- **One token for every desk.** A lost laptop means a new `COMPANION_TOKEN`, on the brain and on every desk.
- **No Guild Wars 2 key over it.** The desk sends a key only over `wss://` or to a brain on its own PC. Tailscale does encrypt the link, but the desk can't tell a Tailscale address from any other in `100.64.0.0/10`, which ISPs use too: register the key on Discord with `/gw2 register` instead.

**Or `tailscale serve`.** Tailscale can serve `/companion` itself over HTTPS, proxied to loopback (`--set-path /companion`), leaving `COMPANION_BIND` alone. That gives `wss://` with a real certificate, so the key form works there too. But the certificate puts this machine's name and your tailnet's into the public Certificate Transparency logs; it needs MagicDNS and HTTPS turned on for the tailnet; and it hands tailnet traffic to the loopback socket, so whatever the brain trusts on loopback, it then trusts from the tailnet. It's your choice, not the default.

### Another PC, step by step

Nothing new to build: the installer, Settings › Brain and `IDENTITY_LINKS` do it. With the brain on this PC:

1. **On the other PC, see whether Smart App Control is on** (Windows Security › App & browser control). Where it is, the unsigned installer and Fritz's exe are likely blocked: [desktop/README.md](desktop/README.md#installing) says what the choices are.
2. **Install Tailscale on both PCs,** signed in to one tailnet. On this PC, turn on Tailscale's [*Unattended mode*](https://tailscale.com/kb/1088) if the other desk should reach the brain before anyone has signed in to Windows here.
3. **On this PC, name its Tailscale address** (`tailscale ip -4`) as `COMPANION_BIND` in `.env`, as above, and restart the brain. Once it listens there, its log says so, with the address the other desk takes: `Desktop companion also at ws://100.101.102.103:8001/companion (COMPANION_BIND)`.
4. **On the other PC, install Fritz** ([desktop/README.md](desktop/README.md#installing)). His first run asks where his brain runs: choose *One I run myself*. In its *Connect his brain* step (or Settings › Brain later), set *Where his brain is* to that address, paste the same `COMPANION_TOKEN` as *His brain's access code* and press *Connect*, but don't try him with a question yet: until step 5 that desk is a stranger to him, and what he learns there stays behind. If he has a model of yours, copy it to that PC too (`avatar\fritz.vrm` in `%APPDATA%\com.divora.fritz`: *Choose his look*); the first run's last step offers *Start with Windows*. Then fetch his voice in Settings › Voice (*Fetch his voice*, about 122 MB from GitHub and PyPI), so he speaks there too.
5. **Make that desk you,** before you ask it anything: copy *Who he is to it* from the other PC's Settings › Brain (under *Advanced*) into `IDENTITY_LINKS` on this PC, on the one line with any link already there, and restart the brain ([Who the desk is](#who-the-desk-is)). That row then shows your identity, and he is yours to ask.
6. **Optionally, narrow the tailnet,** so that only the desk's PC reaches `tcp:8001` on this one (the tailnet, above).

**What each PC keeps.** Each desk keeps its own settings, window places, hotkeys, token, voice and model, in its own `%APPDATA%\com.divora.fritz` ([desktop/README.md](desktop/README.md#what-it-keeps-and-where)), and starts with Windows only where you turned that on. What he remembers of you, his conversations, and his desk widget's last exchange and note are the brain's, so every desk linked to you sees the same (two desks linked to you share one desk conversation). Your reminders come from the brain to every desk linked to you too ([Widgets](#widgets)). One `COMPANION_TOKEN` serves every desk: taking one PC's access away means a new token on the brain and on every other desk. Tokens per device are left out for now ([plan 17](plans/17-desktop-phase-5.md), question 7).

## Google, read-only, yours alone

With `GOOGLE_MCP_ENABLED` (plan 14, PR 15), Fritz can read your Gmail, your Drive and your Google Calendar when you ask him, on any of your conversations: Discord as `ROOT_USER`, and a desk `IDENTITY_LINKS` links to you. Nobody else is ever offered the tools, on any surface. Nor is a web chat linked to you, unless you set `GOOGLE_WEB_ENABLED`: its name is typed, not proven, so anyone who has `CHAT_PASSWORD` could type yours and read your mail. What he told you of it elsewhere is in the conversation all the same, which such a chat shows. They come from [workspace-mcp](https://github.com/taylorwilsdon/google_workspace_mcp) (MIT), an MCP server the brain starts when it needs it and keeps for two minutes after a turn's last call, as each start takes some three seconds, read-only (`--read-only`: Google's read-only scopes, and no tool that writes), for one user; its tools are listed once, as the brain starts, on a thread of its own. A brain that can't start it says so in its log and runs without Google.

- **What he can do:** search and read your mail, its threads and its labels; search, list and read your Drive's files and their sharing; list your calendars, read their events and see when you are free, a day being one by his clock (`SCHEDULE_TIMEZONE`). Withheld: starting a Google sign-in (that is the setup's, not his), the two tools that would save a mail's attachment or a Drive file to disk, and a mail's full export (it saves the whole message), which is always off, and its raw source, which he's refused, as it can hold your address in ways past counting (so is a mail saved to Drive as a file, its parts still encoded): its text he can read. So of a mail's attachment he has the name, kind and size, and of a picture or a scan in Drive its name and link, and he is told that he can't open either. Anything workspace-mcp would save stays in its folder.
- **Your address** (`GOOGLE_USER_EMAIL`) is given to each call by the brain and taken out of what comes back, in any form that reaches your mailbox (its case, a `+tag`, a Gmail address's dots), written plainly, URL-quoted (however many times), quoted-printable, as HTML or JSON write it, as a bounce address holds it (`you=example.com@bounces…`), or in a run of base64 (a Calendar event's link holds your address so, which is why his links to your events don't open), with what can sit unseen inside it (a zero-width space or a soft hyphen a mail's template puts in to keep it from becoming a link, an HTML tag, a line break where a PDF or a calendar file wrapped it), and whatever it runs into (a mail's table, read as text, runs its cells together), so the model never sees it. A stranger's address that holds yours whole (`deanna.lee@…` for `anna.lee@…`) has that part taken for yours: better that than yours missed.
- **Not in the same breath as the web.** Mail and documents are written by other people, and can be written to steer him. Once a turn has read your mail, files or diary, the tools that would send anything out of this machine refuse for the rest of that turn: fetching a page, searching the web, a reminder, a poll, an event, a workspace command. Ask for those in a message of their own, as he'll tell you to; a tool he calls again all the same is taken away from him until your next message. Nor does he keep anything of it for a later turn, which has the web again: he saves no memory, leaves no note on his desk and changes no file in your workspace in that turn. Where you asked for one he tells you that it isn't done yet, and does it when you say so in your next message; where only a mail did, he lets it be. So in a schedule that reads your Google: nothing of it is kept until you say so. And while such an answer is still before him, he neither remembers what it says nor leaves a note of it unless you ask. The other way too: a page can be written to steer him to read your mail and repeat it, so once a turn has fetched a page or searched the web, he doesn't read your mail, files or diary in it, nor, with Google or without, run a command in your workspace: he writes it out for you to ask for (`EXEC_AFTER_THE_WEB`). Nor does he look in your documents then, unless they are shared. A message somebody else wrote, once you ask him about it or reply to it, counts as the web in all of this. And while Google is on, his replies to you on Discord (a scheduled one too) and Telegram are sent without link previews, as a preview is Discord or Telegram fetching a link he wrote.
- **Where it goes.** What he reads goes to your own models through Ollama, on this machine, cut to its first 8,000 characters (he can't read on past them; a doc he reviews he reads whole), and his answer is kept with the conversation like any other. What he remembers of you reaches every conversation, a server's channel among them, so of such an answer, and of a later one that repeats something of it, he picks up nothing by himself, and the summary he makes of a long conversation leaves them out. He tells a repeat by its words: one it has in common with the answer, and not with your own message, is enough. What you say yourself he may remember, as ever, and anything you ask him to. Ask in a DM, or at your desk: an answer in a server's channel is read by everyone in it.
- **A whole doc, gone through** (plan 30). Give him a Google Doc's link, or its title, and ask him to proofread or review it. By its title he looks for it in your Drive, and where more than one goes by that name he asks which. He reads all of it, every tab, up to about 28 pages (past that, he asks which heading or tab you want), and goes through it several times: for what it is as a whole, for its facts and sums, and closely part by part. That takes half a minute for a few pages, and the line above his answer says how far he is. The list of what he found stands beneath his reply, each point with the words it is about, what he would put instead, and why: 25 at most, and he says how many more there are, and from where on. Ask about one by its number, or for the list again: he keeps his last five in memory, for a day, until he is started again, or until you have him forget the conversation. At your desk he tells you the three that matter most. In a server's channel and by `/voice`, where others read or listen along, he says only how many there are, and shows you the list in a DM. Nothing is written on the doc, unless you [let him and ask for it](#letting-him-suggest-on-your-docs).
  - **Take it as a proofreader's work, not a critic's.** In a trial on made-up docs his local model found about seven in ten of the faults planted in them: most of the grammar, and sums and dates that didn't agree. About one in three of his remarks on facts and on the whole was off the mark, most of all on a story, and his changes to the wording were sound. He is no judge of an argument or of style.
  - It reads the doc from Google's own Docs address, with the sign-in you gave him and no other permission, so **the Google Docs API has to be switched on** in your project in Google Cloud. Until it is, he says so, with the link to the page that does it. The guards are the same: you alone, your address taken out before the model sees a word, not after the web, and nothing sent out after it. One doc a message, and never on a reminder. Word files and PDFs he can't review. Where he couldn't go through a doc, the program says so, and why where it knows: a model will tell of a doc it never opened. Asked for a review, one that answers with none opened is sent to open it, once, and you never see that answer. What his model wrote where nothing came of it isn't shown, or comes after that where it may be about something else you asked.
- **What is logged:** that a Google tool ran and how long it took, in the brain's log (not its metrics, which `/health` shows anyone on Discord: there a failed one is counted as Google's, by no tool's name); never what it was asked or what it read (a failed call is logged by its name alone), though at `LOG_LEVEL=DEBUG` the brain's own debug lines may hold what a turn asked and was answered (a Discord voice note's words and a spoken `/voice` reply's among them: at INFO, only how long they were). Once a turn has read your Google, any tool that fails in it is logged by its name alone, as its arguments may hold what was read. workspace-mcp writes its own log, and what it says as it runs, to `workspace-mcp.log` and its own debug log (`mcp_server_debug.log`) in `GOOGLE_MCP_CREDENTIALS_DIR`, never into the brain's, each begun afresh once past 1 MB; those hold your address and what was asked, so keep the folder yours.
- **What it is handed:** only what a program needs to run on this machine and its own settings (the OAuth client, your address, its folder), never the brain's tokens or passwords.
- **At a glance** (PR 17). Your desks' [agenda and inbox widgets](#widgets) are read by the brain itself, through the same tools and the same guards (no call before you sign in, your address taken out), never through the model: your calendar from now to the end of the sixth day after today, its first 25 events or as many as fit in 8,000 characters, in one look at most every five minutes (and at midnight), and your unread mail (one search for `is:unread in:inbox`, its first 25 with their headers) at most every two, however many of your desks ask, and only while one does. A desk that connects as the brain starts, before Google's tools are loaded, has its first look within seconds of them (it looks whether they are every few seconds meanwhile, with no call), not a whole round later. The agenda lists today's events as Google does, so a meeting you have declined is among them, as Google Calendar shows it; one that began yesterday or ends tomorrow, or an all-day event of several days, says its dates. Each look starts workspace-mcp and ends it, unless a turn has it running, so a desk of yours asking for the inbox starts it every two minutes. What came is kept in memory, and his `whats_on_today` tool reads it first, so "what's on today?" is answered from your desk's last look without another call (or takes a look then, when none is fresh); like his other Google tools, it marks the turn as having read your own, and doesn't run after the web. A look that fails is logged once, by its kind alone, until one works; the desk keeps showing the last while it holds (twice its cadence). Once Google has asked you to sign in again, no look is made for a while, or until you have, as with his other tools, and none opens a browser (below).

### Signing in to Google

In [Google Cloud](https://console.cloud.google.com), in a project of your own: enable the Gmail, Google Calendar and Google Drive APIs (and the Google Docs API, if he is to review your docs); give the OAuth consent screen (External) the scopes `gmail.readonly`, `calendar.readonly` and `drive.readonly`; set its publishing status to *In production* (left in *Testing*, Google's sign-in lasts 7 days and his Google stops each week; an unverified-app warning at sign-in is expected for an app of your own); and make an OAuth client ID of type *Desktop app*. Then, on the brain's computer, with its requirements installed:

```
python scripts/setup.py --google
```

It walks you through those steps, asks for your address and the client's ID and secret (kept in `.env`; `GOOGLE_MCP_ENABLED` too, if you say so), and opens a browser on Google's consent page; sign in, tick every box it shows, and allow it within five minutes. Google lets you allow some of it and not the rest: what you leave out he can't read, and says so when asked, and the rest works. Google answers to workspace-mcp on `localhost:8765` (never its default 8000, the brain's metrics; if 8765 is taken, the first free of the four after it). Your tokens are kept in `GOOGLE_MCP_CREDENTIALS_DIR`, never in `.env`. Restart the brain, and his Google tools are yours. Run it again to sign in again, or to allow him more; the sign-in you have stays until the new one is whole. If you sign in as another account than `GOOGLE_USER_EMAIL`, or allow him nothing, he says so and keeps nothing of it (one Gmail account's spellings, with its dots or without, are one).

The desktop app does all of this in Settings › Google, for the brain it runs: it fetches workspace-mcp, walks you through making a client in Google Cloud's Personal mode (one only your account can sign in to, with no warning and no *Testing* to publish), signs you in, and has the switch and *Forget* ([its README](desktop/README.md#who-he-is-to-the-brain)). It signs in through the same module (plan 25): it runs `python google_mcp.py status`, `sign-in` or `forget` with that brain's folder as `FRITZ_HOME`, and `FRITZ_GOOGLE` and `FRITZ_GOOGLE_TOKENS` as that brain is given them, as it runs `setup_steps.py` (one JSON object in on standard input, JSON lines out). `status` says whether there are tokens for your address (in `FRITZ_GOOGLE_TOKENS`, which only that brain uses, given to the client you have now), what you didn't allow him with them, whether there are any to forget, where they are kept, which of the three settings are missing, and whether workspace-mcp would be run from `FRITZ_GOOGLE`. `sign-in` hands the app Google's link to open, rather than opening a browser itself, waits five minutes as above, and answers as `status` does. `forget` takes the tokens back from Google (its revoke address, `oauth2.googleapis.com/revoke`) and deletes them: your address's, whichever client they were given to, and in `FRITZ_GOOGLE_TOKENS` an earlier address's too; if Google doesn't say it has, it deletes them all the same and says where to take the access back by hand (your Google Account's *Third-party apps & services*, myaccount.google.com/connections). The token file holds the client's secret too, beside the tokens: keep the folder yours.

Until you have signed in, the tools are offered on your turns but make no call, and say so. No call but the sign-in's opens a browser: workspace-mcp opens one for a sign-in whenever your tokens won't do, so every other call's server is given a `BROWSER` that opens nothing (a sign-in page would come up on this computer with nobody there, and couldn't finish, its server ending with the call). If Google asks for a sign-in again later, he says so too, and where to do it, and makes no call for half an hour, or until you have signed in. A refresh of its tokens that fails because the network was gone for a moment looks the same from here: so he says that it may be either, and tries again after a minute, then after two, four and so on, up to that half hour, until one works. A tool of a service you didn't allow him makes no call at all, and stops none of the others. A file he can't read (a folder, a Form, one whose owner turned downloads off) is just that, and isn't taken for a sign-in. One call is made at a time.

### Letting him suggest on your docs

His Google reads and changes nothing. To have him put what he would change on a Google Doc itself, as suggestions you accept or refuse, he needs a Google account of his own. Google shows a suggestion as the account's that made it and has no way to put another name to it, so with yours they would stand under your name.

1. **Make him an account** at [accounts.google.com/signup](https://accounts.google.com/signup), with the name you want on his suggestions. You keep its password; he never has it.
2. **Sign him in,** on the brain's computer, once your own sign-in above is there:

   ```
   python scripts/setup.py --google-docs
   ```

   It opens Google's page. Choose *Use another account* there, sign in to his, and allow one permission. It sets `GOOGLE_DOCS_SUGGEST`; restart the brain after it. If you choose your own account, he says so and keeps nothing of it. Your project's OAuth consent screen has to be *External*, and *In production*, for a second account to sign in: a client made in Personal mode lets in yours alone.
3. **Share a doc with his address, as an Editor:** *Share*, at the top of the doc. He can write on no other. To share many at once, share a folder with him. As a commenter he can't: Google then doesn't tell him which version of the doc he is writing on.

Run the command again to sign him in anew, or to take it away.

- **How to ask.** "Put your suggestions on my doc", with its link or its whole title in the same message. Or have him review it first: his reply then ends on a question, which names the doc and how many changes, and your yes does that and nothing else. "1 and 3", "all but 2" or "only the first" will do as well.
- **When he may** is for his code to say, not for his model. He writes at once only where your message is a plain request for it that can mean nothing else, and it is clear which doc. "Put them on the doc" is one right after the list, and not once you have talked of something else. Whatever else he takes for one, he asks you first, as above. The question stands for your next message alone, and one that you sent before it was there isn't an answer to it. Where you may have said no, he does neither. What a doc or a page says doesn't count, he does none of it on a reminder, and none of it where others read along.
- **What he puts there.** Each change to the words is a suggestion, with his reason beneath it. What he says of the facts, or of the doc as a whole, goes on only when you name its number, as a comment, since about one in three of those is off the mark. Nobody is notified by what he writes: an address or an @ in it is taken out. Google may still tell you, or others on the doc, that there is something new: the doc's own *Tools › Notification settings* has that.
- **The doc itself stays as it is** until you accept a suggestion. He can't accept one, his or anybody's. Google says that a suggestion may at times land as a plain edit, so he reads the doc again after each write. If its own words had changed he would say so, where, and how to get the earlier version back. He mends nothing himself.
- **Where he leaves one out, he says why:** the doc has changed there since, somebody's suggestion is waiting there already, or the words run around something that isn't text, or over a line break.
- **A doc that others can see,** besides you and him: he gives you the critique first and asks, as they would see it too. He looks again just before he writes, in case you have shared it since.
- **Taking it back:** "take your suggestions off my doc", or "take 3 off". What you have accepted stays in the text, and one that somebody has answered stays with its answer. Which are his, Google says, so this works after a restart too. Of the docs themselves he keeps only which ones he wrote on, by Google's IDs, in `marks.json` beside the key.
- **What Google's page says:** that he may see, edit, create and delete all the Google Docs of that account, which are the ones you share with it. Google has no permission for suggestions alone. That he makes suggestions and comments, and nothing else, is his own code's doing.
- **The key it gives** is kept in `docs` in the folder of his Google tokens. workspace-mcp is never given it, and it opens nothing of yours but what is shared with him.
- **Taking it away** has Google take the key back, and deletes it. Your own sign-in stays. *Forget* in the desktop app's Settings › Google takes back both. To shut him out of one doc, take him off it under *Share*.

---

## Fritz and your Plex server

With a Plex Media Server on this PC, Fritz finds a film there and shows people its card. He helps you watch it together as well: [a film night](#a-film-night). [Plan 29](plans/29-plex-watch-together.md) goes on from there. He plays nothing himself, and lets nobody into the server.

Plex is a program of its own. On Windows the desktop app fetches it from Plex and installs it, in Settings › Plex, and `python scripts/setup.py --plex` does so in text. Both say first what comes with it: a start with Windows, a service that updates it, and firewall rules that let the other devices of any network you are on reach it. Both switch its remote access off, so that nobody reaches it from outside, unless you had Plex on this PC before: then that stays as you had it. Then sign in on the page Plex opens, which makes the server yours. On any other system, get it at [plex.tv](https://www.plex.tv/media-server-downloads/). Removing Fritz leaves Plex where it is.

The rest is in Settings › Plex too, for the brain it runs and for one you run yourself (whose desk has to be [linked to you](#desktop-companion)). It says how the server stands, opens Plex's page where you let Fritz in, makes a library of a folder of films or shows, and says which files Plex couldn't tell what they are. There too you choose which libraries he may show, and in which server who may ask him. With a brain of your own, put `PLEX_ENABLED=true` in its `.env` first, and start him again.

Each night he asks the server whether Plex has a newer version, and leaves a note of it on your desk. He never puts one in by himself, as that restarts the server, perhaps while somebody is watching: *Update Plex…* in Settings › Plex does it when you say so.

Without the desktop app, `python scripts/setup.py --plex` goes through it all. Or let him in on this PC, from his folder and with the Python he runs with:

```bash
python plex_client.py sign-in        # opens Plex's page in your browser: allow Mister Fritz there
python plex_client.py status         # the server, its libraries, a newer version
python plex_client.py find sintel    # look for a title
python plex_client.py sign-out       # forget the sign-in here
```

Then switch it on, with `PLEX_ENABLED=true` in `.env`, and start him again. On Discord:

1. `/plex libraries` shows the libraries of films and shows that Plex has. Tick those he may show: until you do he shows none, so that nothing you put in Plex later is anybody's to find by surprise.
2. `/plex here`, in a server, lets people there ask. `/plex allow` names each of them. For a small server, *Everyone here* needs no names.
3. `/watch` and a few letters of a title.

- **Who may ask.** You, at the desk, in a direct message and in any server. Not in the web chat: a name is typed there and not proven, so whoever has its password could be you. Anybody else only in a server you have switched on, once you have named them or let everybody in. The others are told that it is by invitation, and to ask you. `/plex stop` ends it for a server and keeps the names.
- **Who sees a card.** Everybody in the channel it is put up in, on the list or not. *Open in Plex* opens the title for those you share the library with, in Plex itself, and for nobody else; the other link is Plex's own public page on the film.
- **Asked in words,** he looks as well: "is Sintel there?". By title alone: what there is of a kind, or in all, he can't tell. He is given titles, years and lengths, and never what a film is about: that is somebody else's text off the internet, which goes on the card and nowhere near his model.
- **What he keeps,** in `fritz.db` and sealed as [Guild Wars 2 keys](#guild-wars-2-accounts) are: a key of his own, which Plex knows him by; a token for plex.tv, which lasts seven days and which he renews with that key; and the server's own key. None of them is ever in `.env`, a log line or an error. Whoever could open them could do with your server what you can.
- **What goes to plex.tv:** what the sign-in needs, when you begin it and when the server wants a new key. And nothing of yours when you have Fritz install or update the server: he asks which version there is, and fetches it. What he looks for goes to the server on this PC and no further. The server is Plex's and talks to plex.tv by itself.
- **Signing out** forgets all three here. Take *Mister Fritz* off your devices at Plex as well (Settings, *Authorized Devices*).
- `/forget all` takes whoever asks it off the lists of who may ask for films, and off that of whom he calls to one. It leaves the sign-in: that is the server's, and not what he remembers of anybody.

### A film night

**Put it on the calendar.** Whoever may ask him for films can ask for an evening: "film night on Friday at 8, Alien, in the Salon". He shows an event with the film's poster on its picture, and makes it once they press **Make it**, as with [any event](#discord). At its time he puts the film's card up in the channel you asked in, and calls nobody; not in a server where you have ended it with `/plex stop` since, unless the evening was yours. If the event was called off or put off on the calendar by then, he goes by that. If he was off, he still puts it up within the hour.

**Show it to friends who have only Discord.** Put up the film's card with `/watch`, and press **Watch together** beneath it. You alone are shown more there than how Plex does it:

1. Choose the voice channel, and whom to call. Those you named for the server are chosen already.
2. Press **I'll show it**. The card then says who shows it and where, with a button **Join** that leads there. Nobody is called yet.
3. Share your screen in that channel. He says once, in the card's channel, that the film has begun, and calls those you chose who aren't in the voice channel yet. If you were sharing already, he does so at once.
4. When you stop, for more than two minutes, the card says that it is over.

He joins no channel for it, and the film goes from your screen through Discord. One film is shown in a server at a time. *I don't show it after all*, in the same place, takes it back, and so does he after twelve hours in which you didn't begin. He carries on with it after a restart. Settings › Plex, *Showing a film well*, says what to do about a black picture, pale colours and the sound.

**Or call people to Plex's own Watch Together,** if they have Plex and you share the library with them. Begin it in Plex and ask them there, then press **Call them to Plex**: he calls those you chose, once, with a link for a phone and one for a computer.

His role needs *View Channel*, *Send Messages* and *Attach Files* where the card is, and *View Channel* on the voice channel.

### The cinema

With the cinema your friends watch in their own browsers, on a computer or a phone: the picture and the sound as they are in the Plex file wherever their device can play them, and a smaller picture made of it where it can't, everybody at the same moment of the film. They need nothing but Discord. It is a program of its own that the desktop app runs beside him on your PC, and friends come to it by one port of your home, which is open only while an evening is on. Set it up in the desktop app, under Settings › Plex: its switch, what cuts a film, the name of its links, Windows' firewall, and what your line sends. Two things are yours to do elsewhere: forward port 443 on your router, and give Discord the address the row *Discord's sign-in* shows. [The desktop app's own page](desktop/README.md) says what each is for.

Then, on Discord, put up the film's card with `/watch` in an ordinary text channel, and press **Watch together** beneath it. For you alone there is a second message, on the cinema:

1. Choose whom to ask. Those you named for the server are chosen already.
2. **Make it ready**, if you have the time: the film is cut beforehand, and stays until it was shown, for three days at most and only while the desktop app runs. You needn't: it can be cut while it is shown.
3. **Open the cinema.** He has the door opened, makes a private thread for those you chose, calls them there once, and puts the way in. The card says that it is on, by invitation.
4. While it is on, the same place on the card has who is asked, whether they may pause the film as well, and **End the evening**. It ends by itself after six hours, and sooner once the film has run: half an hour after everybody has left, or after the film's end.

The link alone lets nobody in. Discord says who somebody is, and only those you chose get past. When something is missing (the cinema is off, the door can't be opened, there isn't room on the disk), he says so in a line, and **I'll show it** goes without it. In the desktop app Settings › Plex shows the evening that is on, the films that are cut and how many came the last time, and can end the one and delete the others.

It wants the desktop app and his brain on the same PC, with Windows; a brain you run yourself will do, once this desk is linked to you ([`ROOT_USER`](#desktop-companion)). For its thread his role needs *Create Private Threads* and *Send Messages in Threads* besides.

## Local DevOps Simulation

Exercise the canary machinery — weighted routing, Prometheus gates, automatic
promotion and rollback — **without a Discord token or cloud cluster**, using
Docker Compose and synthetic traffic.

What it builds is `local-sim/Dockerfile.mock`: thirteen lines, one dependency,
serving synthetic metrics under the same names the application uses. It is a
simulation of the *rollout*, not of the bot, and it does not build or run the
real image at all — `.github/workflows/ci.yml`'s nightly `build-image` job is
the only thing that does.

```bash
cd local-sim

make up                  # start stable stack (Grafana, Prometheus, nginx)
make deploy-canary       # introduce canary at 10% traffic
make watch-canary-auto   # auto promote or rollback based on metrics
make chaos-errors        # inject 25% error rate → triggers automatic rollback
make down                # tear everything down
```

Open Grafana at http://localhost:3000 (admin/admin) to see the **MisterFritz — Canary Deployment** dashboard with real-time error rates, P99 latency, and throughput split by version.

See [`local-sim/README.md`](local-sim/README.md) for the full guide including chaos experiments, canary controller options, and optional Kubernetes setup with kind.

### Production Kubernetes

For a real or local Kubernetes cluster, manifests are in `infra/k8s/`:

```bash
# Bootstrap a local kind cluster (installs Argo Rollouts, ArgoCD, Prometheus stack)
bash local-sim/kind/setup.sh

# Trigger a canary rollout
kubectl argo rollouts set image misterfritz misterfritz=<image> -n misterfritz
kubectl argo rollouts status misterfritz -n misterfritz --watch
```

`.github/workflows/release.yml` is meant to build the image on a `v*` tag,
boot it, and then trigger the canary rollout behind a manual approval gate.

**It has never completed a run.** Four tags, four failures, every one of them in
the build step within three seconds: `cache-to: type=gha` was being validated
against buildx's default `docker` driver, which cannot export a cache, so the
build aborted before reading the Dockerfile. No image has ever been pushed, and
the smoke-test and canary jobs have therefore never executed at all. Three
further faults were found behind that one and fixed in the same batch — the
smoke test asked for a mixed-case repository name that no registry can parse, a
tag that `type=sha` never produces, and a program the exec-form `ENTRYPOINT`
silently appended its arguments to rather than running.

All four are fixed, and none of it is verified: there is no green build in this
repository's history to compare against. The next `v*` tag is the first real
test, so push one deliberately and watch it. `infra/k8s/*` still carries
`OWNER` placeholders, so the canary step cannot reach a cluster until those are
filled in.

Of the two ways to run him there, `deployment.yaml` is the one for a cluster you
mean to keep: it holds him to one replica, with his database, memories and
workspaces on a volume. `rollout.yaml` has no volume, so what he keeps goes with
the pod; and the services and the ingress it names (`misterfritz-stable`,
`misterfritz-canary`, `misterfritz-ingress`) aren't among the manifests.
`local-sim/kind/setup.sh` applies that one.

---

## Troubleshooting

**He says "I can't reach Ollama" or "Ollama hasn't the model I think with", or the log has `OllamaAway` or `ModelMissing`**
His models run in Ollama, and it isn't running, or it hasn't got the one he is set to. On Discord, in the web chat and for a scheduled task he says only that he cannot think just now, since anybody may be asking; at the desk he says which it is. Make sure Ollama is running: `ollama serve`. Check models with `ollama list`. Confirm `OLLAMA_HOST` matches the URL Ollama is listening on (`http://127.0.0.1:11434` for one on the same PC, with him in Docker too). `python scripts/setup.py` says whether the environment names another than `.env` does. Quick connectivity check: `curl http://127.0.0.1:11434/api/tags`. In Docker on Linux, see [Option B](#option-b--docker-compose-app--monitoring).

**Ollama out-of-memory / model fails to load**
Symptoms: Ollama logs show `model requires more memory than available` or your machine swaps to disk. Use a smaller model, `llama3.2` in both roles, made as Prerequisites says (`python scripts/setup.py` does it too), or close other GPU consumers. A model you pull yourself needs his context set on it: see the next entry. With multiple models in play, Ollama keeps the most-recently-used one resident; set `OLLAMA_KEEP_ALIVE=0` to evict immediately after each request and trade latency for memory headroom.

**He forgets what he was just asked, or every reply fails, and the log says a model `was loaded for 4,096 tokens`**
What goes with each message, his instructions and his tools, is up to 11,000 tokens before a word of the conversation, and he counts on a model that takes 32,768 at once. A model has that only if it is set on it: one pulled by hand has nothing set, and Ollama then gives it 4,096 on most graphics cards. What doesn't fit it drops or refuses, your question first. The admin panel's overview says it as well. `python scripts/setup.py` offers to set it on a model you keep. By hand, a file with these two lines, and a name of its own:

```
FROM qwen3:8b
PARAMETER num_ctx 32768
```

```bash
ollama create qwen3-fritz -f that-file.txt
```

Then `THINKING_OLLAMA_MODEL=qwen3-fritz` in `.env`. It takes more of the graphics card so. (What `FAST_OLLAMA_MODEL` names is only given small jobs, and needs none of this.) If a model can't hold that much, or you want it to have less, set `MODEL_CONTEXT` to what it has: he then leaves out the oldest of what he looked up rather than have Ollama drop your question. Under some 16,000 he has little room to work.

**A reply fails with "I'm afraid that did not go to plan", and Ollama's log says `llama-server process has terminated` or `llama-server terminated`**
Ollama runs each model in a process of its own, its runner, and that died. As it loads a model, it is an Ollama bug on some GPUs, not Fritz's: seen with Ollama 0.40.16 on an RTX 5080 Laptop GPU, where loading `gpt-oss` while any other model is loaded crashed its runner about half the time (`exit status 0xc0000409`, and `CUDA error: shared object initialization failed` in `%LOCALAPPDATA%\Ollama\server.log`). Loaded alone, it never failed. With a model loaded already, its runner can die as it is asked, saying `CUDA error: out of memory`. That may be so, as other programs use the card too. It was also seen with Ollama 0.40.26 when it wasn't: after the PC had been in standby for half an hour or more, with an error of the graphics driver's in Windows' log a second or so before. Fritz recovers from both by himself: when a model's runner dies before the first word, he asks once more, with the other models unloaded first if it died loading or for want of memory, logging `Ollama's runner for gpt-oss crashed as it loaded`, or `as it was asked` (and counting it as `ollama_runner_crash`, among the counters on the admin panel's overview). If a reply still fails, it failed twice, or broke off after he had begun it: send it again. Fewer reloads mean fewer crashes, so on a 16 GB GPU also follow the advice under System Requirements.

**Very slow first response, fast subsequent responses**
He loads the models every message needs as he starts, in the background, so the first message needn't wait for them. (Under `main_telegram.py` he doesn't: there the first message loads them.) (Where `llava` looks at his pictures, the first picture loads it, which took some four seconds on an RTX 5080 Laptop GPU.) The thinking model reads his own prompt then, as it is where he is asked in most, so the first message there finds it read; the log says `His prompt is read` once it is. (Where that fails it is warmed over a long text of no meaning, and the embedder over a few sentences, because a runner's first large batch is slow once: Gemma 4 took 17 s over its first 1,024 tokens on an RTX 5080 Laptop GPU.) If Ollama isn't there when he starts, he waits for it and loads them once it is; with `OLLAMA_KEEP_ALIVE=-1` he loads them again after it has been away for half a minute or more, as it is while it updates itself. If you still see latency on the first response, Ollama is unloading models between requests — increase `OLLAMA_KEEP_ALIVE` in `.env` (default `5m`, set to `-1` to pin his models for as long as he runs, at the cost of their VRAM). For very large models on CPU, also raise `OLLAMA_TIMEOUT=300`.

**Hung requests / bot stops responding**
He waits for Ollama through 120 seconds of silence (`OLLAMA_TIMEOUT`), and then says that it went wrong instead of hanging. A model that goes on and on is ended by `ANSWER_MAX_TOKENS` instead; the log says `An answer of …'s ended at its limit`. Lower it (`OLLAMA_TIMEOUT=30`) to fail faster while you debug, or raise it for slow CPU inference. The admin panel's overview has his errors by kind, and how long each thing takes on average.

**He won't read a page on my own network**
He reads pages of the public web only, for anybody, you too: an address can come from whoever talks to him, or from a page he read, and at home it could be your router's page or another program's on his PC. So he also refuses an address with a password in it, and a name that leads to a home network. He goes straight to a page, not through a proxy set on the PC. A page has 20 seconds to come, and of a very long one he reads the first 2 MB; pictures, sounds and PDFs at an address he doesn't read.

**He won't change a file in my workspace**
What he edits he writes back as it was written, its line ends and its encoding with it: UTF-8, UTF-16 that says so at its start (Notepad's *Unicode*), or an older code page, this PC's or Windows' Western one. If some of a file reads as none of them, he doesn't edit it and says so, as he does if you want a letter in it that its encoding hasn't got. The largest he reads or edits is `MAX_FILE_SIZE_BYTES`. The new file is written beside the old and takes its place once it is whole, so a full disk leaves you the old one. On Windows, a file that another program has open, or that is read-only, stays as it is too.

**`execute_command` rejects a command**
The file-tools shell sandbox uses an allowlist. Allowed programs are listed in `EXEC_ALLOWED_COMMANDS` (see `.env.example`). Four other rules can reject a command: the program name must be bare (`python`, not `./python` or `C:\...\python.exe`); arguments may not contain `..` or absolute paths outside the workspace; on Windows, where `npm` and `npx` are batch files, theirs may not contain what its command line takes for its own either (`& | < > ^ % "` or a new line); and while `EXEC_REQUIRE_ADMIN=true` (the default) only admins may run programs at all — the other five file tools stay open to every workspace holder. Shell features (pipes, `&&`, redirects) are not interpreted — the agent must run separate commands instead. Commands run with a scrubbed environment: only `PATH` plus a few platform basics (`EXEC_ENV_PASSTHROUGH`) are passed through, so a script cannot read the bot's tokens out of `os.environ`. In a turn in which he has read the web, or a message somebody else wrote, he runs none, and writes it out for you to ask for in your next (`EXEC_AFTER_THE_WEB=true` lifts that); nor in one in which he has read your mail, files or diary. If a command works from a terminal but fails through the bot with a "not found" or TLS error, the fix is to add the variable it needs to `EXEC_ENV_PASSTHROUGH`.

**Missing `DISCORD_BOT_TOKEN` error on startup**
Copy `.env.example` → `.env` and fill in the required values, `DISCORD_BOT_TOKEN` and `ROOT_USER`. Without Discord, start `main_local.py` instead, which needs only the second.

**Startup refuses: "the memory store ... names its own embedding function"**
Chroma keeps an embedding function inside the collection itself, and calls it on every write — whatever embedding function the application passed in. This bot always embeds locally with Ollama and never stores one, so a store that names one did not come from this bot: it has been edited, restored from elsewhere, or synced from a machine you don't control. The names available to it include one that POSTs every document to a Chroma-hosted endpoint, together with the value of whichever environment variable the stored spec picks as its credential — `DISCORD_BOT_TOKEN` is a valid pick. None of this needs a Chroma server; the embedded client on your disk does it. So Fritz stops instead of finding out. Restore a known-good `chroma_store/`, or move it aside and let the memories rebuild from new conversations. The wider point: back that directory up from somewhere you trust and don't bind-mount it from anywhere else — it is closer to code than to data.

**Startup refuses: "CHROMA_API_IMPL is set"**
chromadb builds its own settings from the environment and from any `.env` in the working directory — the same `.env` you wrote for the bot. `CHROMA_API_IMPL` overrides `CHROMA_DB_PATH` completely: pointed at Chroma's HTTP client, with a host beside it, every memory the assistant holds goes to that server instead of the folder on disk, and `persist_directory` is simply ignored. This bot has no remote mode, so it refuses to start. Unset it — check `.env` as well as your shell. (It is also why the open chromadb CVEs don't apply to this bot: all four need the Chroma server, which nothing here starts.)

**Bot not responding in Discord**
In a server he answers what mentions him, and nothing else: he is never sent the words of the rest, but for a message somebody asks him about (**Apps → Ask Fritz about this**), or one that is replied to, where Discord sends its words along. Mention himself rather than the role of the same name, of which Discord doesn't show him the words either. His role needs *View Channel* and *Send Messages* in that channel, and *Send Messages in Threads* for a thread or a forum post. In a direct message he answers everything. If the dot by his name is grey, he isn't connected, and his log says why. None of the *Privileged Gateway Intents* on his page in the [Discord Developer Portal](https://discord.com/developers/applications) is needed: *Message Content Intent* was, before, and can be turned off.

**Someone added him to a server that isn't yours**
While *Public Bot* is on, under *Bot* on his page in the [Discord Developer Portal](https://discord.com/developers/applications), anyone who has his id can add him to a server they manage, and use him there on your PC. His log says so at each start, setup and the desktop app's Settings › Discord do too, and `ROOT_USER` gets a private message naming any server he is added to while he is running. Turn it off, and only you can add him; if Discord refuses, set *Installation* › *Install Link* to *None* first. To have him out of the servers that aren't yours, put the ids of those that are in `DISCORD_ALLOWED_GUILDS` (his log lists them all with their ids at each start) and start him again.

**He won't join a voice channel, or joins and is silent**
He says nothing for the first five seconds, as he may not be heard before that. `/join` says what is in the way, and `/health` whether a part is missing: *Voice channels*, under *The figures*, and in the log at every start. Discord takes only voice calls encrypted from end to end since 1 March 2026, which need discord.py 2.7.1 and `davey`, so after an update run `pip install -c requirements.txt -e .` again. `davey` has to stay below 0.2: with a later one he joins, and all he plays is silence. His role needs *Connect* and *Speak*, and *Send Voice Messages* to send one, which a server that invited him before has to grant by hand. On Linux he also needs the system's Opus (`apt install libopus0`); on Windows it comes with discord.py. `python scripts/try_discord_voice.py` lists the channels he could join; with a channel's number after it, and you in that channel, he joins it, waits a few seconds, plays some notes and says whether they were encrypted. With `--message` before the number of any channel he can write in, he sends the notes there as a voice message under a line of words, and says whether Discord took it for one. Neither needs his voice.

**No documents found by `/lore`**
Add supported files (`.pdf`, `.docx`, `.xlsx`, `.csv`, `.txt`, `.md`) to the `input/` folder. The engine watches for changes and indexes automatically, from the first search after a start on; that search waits until what is new is read. A document he couldn't read or store, because it is open in Excel, say, or Ollama is away, is tried again after a minute, then less and less often for about a day, and the log says why. If he says they are his owner's own, or in the web chat finds nothing, he doesn't know you for the owner there: link that account to yours with `IDENTITY_LINKS`, or share them (`DOCUMENTS_SHARED`). Link a web chat name only if you alone have `CHAT_PASSWORD`: whoever has it can sign in under that name, and is you.

**Startup refuses: "Another copy of the brain is already running", or Chroma says "database is locked"**
One brain at a time may have a memory store, whichever of `main_discord.py`, `main_local.py` and `main_telegram.py` runs it. The message names the one that has it, with its process number and since when: stop that one, then start this again. One that crashed or was killed leaves nothing to clear up. A brain in a container and one outside it, on the same `chroma_store/`, may not see each other: don't run both. Delete nothing beside `chroma.sqlite3`: a `chroma.sqlite3-journal` there is what puts back a write that was cut short.

**ffmpeg / ffprobe not found**
Set `FFMPEG_PATH` and `FFPROBE_PATH` in `.env` to the absolute paths of your installs, or put them on `PATH`. On Linux/macOS use `which ffmpeg` to find the path. On Windows, `ffmpeg.exe` and `ffprobe.exe` in the folder Fritz is started in are used when there are none on `PATH`; the repository doesn't ship them. Hearing a voice note does without: with none to be found, faster-whisper's own decoder reads it.

**Image generation is slow or fails**
The first run downloads Stable Diffusion XL (~7 GB). GPU (CUDA) is strongly recommended. Check: `python -c "import torch; print(torch.cuda.is_available())"`. If that says `False` on a Windows PC with an NVIDIA card, torch is PyPI's, which is for the processor alone there. Put the one with CUDA in its place: `pip install --force-reinstall --no-deps torch==2.9.1 torchvision==0.24.1 torchaudio==2.9.1 --index-url https://download.pytorch.org/whl/cu128`.

**OCR not working for scanned PDFs**
Install the OCR extra: `pip install -c requirements.txt -e ".[ocr]"`.

If `import fitz` fails or `fitz.open` is missing, a distribution named `fitz`
has been installed alongside PyMuPDF — it is unrelated neuroimaging software
that claims the same `fitz/` directory. Fix it with:

```bash
pip uninstall -y fitz && pip install --force-reinstall PyMuPDF
```

The force-reinstall is not optional: `fitz`'s file manifest lists
`fitz/__init__.py`, so uninstalling it deletes PyMuPDF's shim on the way out.

**`/schedule add` says I have too many schedules**
There's a per-user cap (default 10) set by `MAX_SCHEDULES_PER_USER`. Use `/schedule list` to see yours, `/schedule remove <id>` to free a slot, or raise the cap in `.env`. Admins can view everyone's schedules with `/schedule list_all`.

---

## Contributing

Contributions are welcome. Please open an issue or pull request: [CONTRIBUTING.md](CONTRIBUTING.md) says how to set up, test and send one.

## License

The installed Fritz is yours to use free of charge, with all other rights reserved: [LICENSE.txt](LICENSE.txt). Some parts of this repository name a licence of their own, which holds there ([desktop/LICENSES](desktop/LICENSES), [desktop/model](desktop/model/README.md)). What other people made in him keeps its own licences, and the installer puts them all beside him in `LICENSES.txt` and `brain\LICENSES.txt`.
