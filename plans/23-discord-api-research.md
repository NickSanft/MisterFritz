# 23. The Discord wrapper against today's Discord API: research and recommendations

_2026-12-21, at 26382f9 (discord.py 2.6.4). Slices D0 to D8 were built
from 22 to 24 December 2026, all but R28, R35 and R37. Nothing in it overrides [DECISIONS.md](DECISIONS.md) or the
plans. Where a recommendation would revisit an owner decision, it says which
one._

_Answered 2026-12-22: [your answers](#the-owners-answers-22-december-2026) to
the thirteen questions are at the end, with three items they added (R38 to
R40), and the plan now follows them. Voice channels stay, on discord.py 2.7.1._

## How this was made

- **A scouting pass** over the Discord side of the brain: about 6,500 lines in
  `main_discord.py`, `bot_commands.py`, the five `relay_*` files,
  `scheduler.py` and `bot_adapters.py`, plus the installed discord.py 2.6.4 and
  its release history on PyPI (2.7.0 on 27 February 2026, 2.7.1 on 3 March
  2026, nothing since).
- **Four research agents**, each reading Discord's own documentation from its
  public repository (`discord/discord-api-docs`, read 2026-12-21, change log
  through the 17 December 2026 entry), discord.py's release notes, source and
  issue tracker, and this repository. Each took one lens:
  - **By date:** every change-log entry from 17 December 2026 back to March
    2025, discord.py 2.5 to 2.7.1, and anything with a deadline.
  - **Commands and components:** slash commands, context menus, modals,
    Components V2, install contexts.
  - **Messages:** sending, reading, mentions, intents, presence, polls,
    threads, events.
  - **Voice and platform:** DAVE, voice messages, who can install the bot,
    webhooks, Activities, monetisation.

  Each claim had to cite the doc section, the library line and the repo line.
  They returned 54 candidates, 63 rejected ideas with reasons, and 36 owner
  questions, which overlap heavily and are merged below.
- **One adversarial check** re-opened the cited docs, library code and repo
  lines and tried to refute each candidate. It confirmed 45, corrected 8 and
  could not confirm 1 (whether strangers can user-install a non-public bot),
  refuting none. It also grouped the duplicates and named five things no
  researcher had weighed. The corrections and those five are folded in below.
- **My own checks** of the claims that matter most: the 1 March 2026 deadline
  and close code 4017 in Discord's docs; discord.py issues #10419, #10549,
  #10548, #10560 and #10520 and their state today (in #10549 a user confirms
  `davey >= 0.1.7, < 0.2` works with 2.7.1); davey's releases and Windows wheels
  on PyPI, and 2.7.1's declared voice extra; the installed library's lack of
  any DAVE code and its voice retry loop; and the repo lines behind R1 to R4
  (the server gate, the bot's constructor, `/join`, the reminder sink). All
  held.
- **Nothing was run.** Not the bot, not the tests, and no call to Discord with
  your token. Three things therefore stay unchecked: whether an edit raises a
  notification (R4, R18), whether `@everyone` counts as mentioning the app for
  the intent exemption (R12), and whether 2.7.1 with davey 0.1.7 and PyNaCl
  1.6.2 carries audio on your machine (R1). Where a claim depends on live
  behaviour it says so, and [A suggested order](#a-suggested-order) starts
  with a short live check.

## The short version

The wrapper is careful work. Relay buttons survive restarts, every echo of
someone's words goes out with mentions off, secrets only travel through a
modal, streaming respects rate limits, members are found without the members
intent, and commands that wait on a store or the network defer first. Three
things stand out against today's API:

1. **Voice channels have very probably not worked since 1 March 2026.** Discord
   now refuses voice connections that are not end-to-end encrypted (its DAVE
   protocol). discord.py 2.6.4 has no DAVE code. And `/join` connects *before*
   it answers, so a friend sees Discord's "The application did not respond"
   rather than Fritz's own error. The fix is discord.py 2.7.1 with the `davey`
   package held below 0.2 (0.2 joins but plays silence with 2.7.1). You've
   chosen that over retiring `/join` and `/leave`. It is half the job: neither
   the installed app nor your own brain's venv has a speech engine, so he also
   needs something to speak with (R40).
2. **A few small gaps let him be summoned or used by accident.** An `@everyone`
   or `@here` post starts a full agent turn. Nothing stops a model-written
   `<@id>` from pinging someone. Most commands inherit whatever the Developer
   Portal's install page says, and nothing tells you if he is public or lands in
   a new server. Each fix is a few lines.
3. **Reminders don't reach people.** A reminder posts "⏰ Running scheduled
   task..." and then *edits* the real text in. The notification shows the
   placeholder, and an edit isn't expected to raise one (worth a look on a
   phone). In a server nobody is mentioned.

Beyond those, the newer Discord features that fit Fritz are modest and mostly
need no library upgrade: a Stop button (the brain already supports
cancelling), timestamps that show in each reader's own time zone, reading
forwarded messages, a status line, and possibly running with **no** privileged
intent at all, since Fritz only acts on what Discord sends without one. Most of
the December 2026 additions (Collapsible, Overflow Menu, Color Picker) are in no
discord.py release yet.

### The ten that matter most

| # | Change | Size | Rec |
|---|---|---|---|
| 1 | Voice channels work again: discord.py 2.7.1 with davey 0.1.7, and a `/join` that answers honestly | M | R1 |
| 2 | A client-wide `allowed_mentions` default, so nothing Fritz writes can ping unless meant to | XS | R2 |
| 3 | `@everyone` and `@here` no longer start a turn | XS | R3 |
| 4 | Reminders that notify: a fresh message with the reminder itself, addressed to its owner | S | R4 |
| 5 | Pin every command to server install, and `/join` and `/leave` to servers | XS | R5 |
| 6 | Know who can add him: warn if the bot is public, tell you when he joins a server | S | R6 |
| 7 | A Stop button while he writes, and deleting your message cancels the turn | S | R7 |
| 8 | Length limits on free-text options (a long `/schedule add` saves, then reports failure) | XS | R8 |
| 9 | Never run a turn on nothing: empty messages, attachment caps, small text files read | S | R9 |
| 10 | Times as Discord timestamps in reminder and schedule replies | S | R10 |

## What it looks like today

- **Library:** discord.py 2.6.4, pinned in `requirements.txt:134` and
  `desktop/brain/lock.txt:56`, with PyNaCl held at 1.6.2 above the library's
  declared ceiling on purpose (`requirements.txt:296-312`, guarded by
  `tests/test_packaging.py:665-709`). No `davey`.
- **Gateway:** `Intents.default()` plus `message_content`
  (`main_discord.py:288-289`); members and presences off. The client keeps
  discord.py's default 1,000-message cache. Handlers: `on_ready`, `on_message`,
  and the relay's `on_interaction`.
- **Chat:** DMs always, servers only when mentioned
  (`main_discord.py:569-574`). A placeholder is sent, streamed into by edits
  every 1.5 s, and finished with fence-aware 2,000-character chunks. Images and
  voice notes are read; nothing else is.
- **Commands:** 19 top-level slash commands, six of them groups (`/schedule`,
  `/forget`, `/workspace`, `/tell`, `/relay`, `/gw2` with `goal`); one message
  context menu (*Block this sender*); confirm views, two modals, embeds, and
  autocomplete on `/relay` and `/gw2`. Global sync on every ready.
- **Relay:** persistent `DynamicItem` buttons, a reply modal read from the raw
  payload, mentions off on both legs, member lookup without the members intent.
- **Voice:** `/join`, `/leave`, and `/voice` playing XTTS output into the voice
  client when connected, uploading a WAV otherwise. Only where the `[voice]`
  extra (Coqui XTTS, torch) is installed: the desktop app's brain leaves it out
  (`README.md:14`), and your own venv doesn't have it either (checked
  2026-12-22), so there `/voice` says he has no voice.
- **Invite** (desktop): six text permissions, scopes `bot` and
  `applications.commands` (`desktop/src-tauri/src/setup.rs:848, 880`). No
  Connect or Speak.
- **Not used:** Components V2 layouts (present in 2.6.4), presence, typing,
  replies, polls, threads, scheduled events, timestamps, forwards, user
  install.

## What to keep

These are right as they are, and the newer docs confirm them:

- **Streaming pace and limits.** One edit per 1.5 s per placeholder
  (`fritz_utils.py:277`), bounded retries that give up on 404 and 403
  (`main_discord.py:117-179`). Discord publishes no fixed edit rate and says to
  follow the rate-limit headers, which discord.py does per bucket.
- **The 2,000-character cap** handled by fence-aware chunking
  (`bot_adapters.py:87-127`) and a tail window while streaming.
- **Mentions off wherever someone's words are echoed**: the relay's two legs
  and the commands that repeat what a person typed (`relay_agent.py:308, 387,
  403`; `relay_router.py:256, 316, 520-523`).
- **Member search without the members intent.** `fetch_member` and a prefix
  `query_members` (`relay_agent.py:176, 212`). The docs confirm neither needs
  the intent, a prefix query returns at most 100, and the August 2025 rate limit
  applies only to whole-list requests. This answers plan 12's open experiment
  on paper.
- **Replies recognised by message type**, not by the reference, so forwards,
  pins and poll results never route as relay replies (`relay_router.py:109-116`).
- **Contexts, not the deprecated `dm_permission`**, on every group that sets
  them (`bot_commands.py:794-802, 1444-1449, 1705-1709, 1930-1934`).
- **Restart-proof relay buttons and modal**, read from the raw payload, with a
  reader that already accepts both the old Action Row and the new Label shapes
  (`relay_router.py:581-683, 776-789, 829-856`).
- **Defer first** wherever a store or network call sits behind the worker pool;
  one error path for app commands (`bot_commands.py:105-160`).
- **Secrets only in a modal**, and pasted keys refused before any public defer;
  a pasted key in a server deleted only after a Manage Messages check.
- **Global sync on ready.** Guild-scoped commands don't work in DMs, where
  `/relay` and `/gw2` are used, and a bulk overwrite counts only new commands
  toward the daily create limit.
- **Attachments downloaded at once**, so signed, expiring CDN links never bite.
- **One privileged intent, not three**, and distinct exit codes for a refused
  token and a switched-off intent.

## Recommendations

Each has a size (XS under an hour, S under a day, M a few days, L a week or
more), the evidence, the change, and any decision it touches. ✔ means the
checker confirmed it. ◐ means it corrected something, and the wording below is
the corrected one. ? means the fact that matters most could not be confirmed.
R16 came from a researcher's side note and was checked by me.

### A. Voice, and the library upgrade it needs

**R1 ◐ Voice channels work again: discord.py 2.7.1 with davey 0.1.7** (M; chosen
2026-12-22 over retiring `/join` and `/leave`). Discord's change log of 2
September 2025, *Deprecating Non-E2EE Voice Calls*, says only end-to-end
encrypted calls are supported from 1 March 2026, in server voice channels as in
DMs; the voice docs say a client that does not send `max_dave_protocol_version`
has no DAVE support, and the voice gateway closes such a connection with code
4017 (*E2EE/DAVE protocol required*). The installed 2.6.4 sends no DAVE field
(`site-packages/discord/gateway.py:868-879`) and has no DAVE code at all.
discord.py issue #10419 (3 March 2026) is exactly this: `channel.connect()` on a
pre-2.7 install fails five times with 4017, and the maintainers' answer is to
upgrade. On 4017 the library retries five times with 1, 3, 5, 7 and 9 s sleeps
(`voice_state.py:398-421`), while `/join` awaits `channel.connect()` before
sending any response (`bot_commands.py:1324-1339`). The three-second window
closes long before, so neither "Joined" nor "The channel declined my company"
can be delivered. `/voice` then never finds a voice client: with a speech engine
it uploads the WAV (`bot_commands.py:1247-1257`), and without one it says he has
no voice, so either way nothing looked broken.

*The change:* `discord.py==2.7.1` and a new `davey==0.1.7` line in
`requirements.txt`, with a note in the style of the PyNaCl one; the same in
`pyproject.toml` and a regenerated `desktop/brain/lock.txt`. **Pin davey below
0.2:** davey 0.2.0 (2 November 2026) and 0.2.1 (12 December 2026) moved key
handling into calls discord.py 2.7.1 never makes, so audio goes silent with no
error (discord.py issues #10549 and #10557; the fix, PR #10548, is open and
unreleased). davey 0.1.7 ships a Windows wheel for Python 3.12. Keep PyNaCl
1.6.2: 2.7.1's voice code uses the same three `nacl` names the existing test
checks, and 2.7.1 still declares `<1.6`, so that test keeps passing. Do not ask
for `discord.py[voice]`: the repo names PyNaCl directly, so the extra would
fight the 1.6.2 pin, and its unbounded `davey>=0.1.0` would pull the silent 0.2.
Then make `/join` defer first, connect with a shorter timeout, catch the 4017
close, a timeout and the missing-davey `RuntimeError` separately with copy that
says voice is unavailable and why, check Connect and Speak for `guild.me` first
and name the missing one, and `move_to` when already connected elsewhere in the
server. Where he has no speech engine, `/join` says so rather than sitting in the
channel with nothing to say. Report voice readiness once at startup and in
`/health` (discord.py and davey versions, opus loaded, ffmpeg found, a speech
engine or none). Add Connect and Speak to the
desktop invite (`setup.rs:848`, 274878024704 becomes 274881170432) and
`integration_type=0` to the link; servers that already invited him need his
role edited or a re-invite.

*Upgrade risk:* 2.7.1 rewrote how views are stored, and upstream issue #10560
(open, 23 November 2026) reports `DynamicItem` templates being unregistered
when a mixed view stops. The relay's four rules at `relay_router.py:445-464`
were learned from 2.6.4's source, and it reads the private
`_view_store._dynamic_items` (`relay_router.py:703-737`). Re-run
`tests/test_relay_buttons.py` and press a relay button sent *before* the
upgrade, after it. `handle_tree_error`'s private `_has_any_error_handlers` and
both modals (2.7.0 makes `Modal` raise at five items) need a look too. davey is
a third-party, single-maintainer native wheel, so under Decision 9 it needed your
say, which answer 1 gives. It goes in core beside PyNaCl, as R40 lets the
installed brain speak, and must pass the brain pack's licence check (MIT by
classifier; the PyPI licence field is empty). *The live check:* the audio is
proved with any short sound played in a channel, so it doesn't wait for R40.

The upgrade also brings modal checkboxes, radio groups and file upload, the
`app_commands.Timestamp` transformer, FFmpeg errors reaching `play(after=)`,
and an aiohttp websocket deprecation fix. None of those is needed today.
*Corrected:* one researcher had the size as S and another the symptom as the
butler's error line. It is M once the sign-off, lock, licence gate and relay
re-test are counted, and a friend sees a timed-out interaction; both are
reflected above. *Decisions:* 9 (the hand-reviewed freeze).

> **Built 2026-12-22** (`discord_voice.py`, `scripts/try_discord_voice.py`),
> and heard in a real channel that day. *The first try wasn't heard:* four notes
> at a fifth of full volume, begun a fifth of a second after he came in, though
> every packet was encrypted. Twelve seconds at half volume, begun after five,
> were. Which of the three did it wasn't looked into, so R26 and R40 should not
> let him speak the moment he arrives, and should find out how long is enough.
> Where it differs from the text above:
> - *A 4017 isn't told apart from any other silence.* The library retries it by
>   itself and says nothing until the time is up, so the reason is in the log
>   alone. With davey it shouldn't come; without it the library refuses first,
>   and that is told.
> - *His call is a class of ours* (`discord_voice.Call`). The library's own
>   `disconnect` leaves its connecting to go on, so `/leave` could be undone a
>   moment later, and it waits as long again for Discord to say he has left: 40
>   seconds for a failed `/join`, and longer than the ten the desktop app gives
>   his brain to stop. Ours stops the connecting and waits two.
> - *A move undoes his being deafened*, so it is asked for again.
> - `/join` refuses without a speech engine, so until R40 it is
>   `scripts/try_discord_voice.py` that proves the sound.
> - The licence check found MPL-2.0 code inside davey (`hpke-rs`), unchanged:
>   the brain pack's notices name it and where its source is.

**R26 ✔ `/voice` comes to you, speaks in turn, and leaves by itself** (M, after
R1 if voice stays). Only `/leave` ever disconnects him. `/voice` with no voice
client says *you* are not connected even when you are sitting in a voice channel
and he is not (`bot_commands.py:1255`). A second `/voice` while one is playing
raises `ClientException('Already playing audio.')`, but the block only catches
`AttributeError` (`bot_commands.py:1258`) and no `after=` is passed, so FFmpeg
failures are silent. There is no test for `join_slash` or `leave_slash`, which
is partly how a nine-month outage could go unseen. Join the caller's channel
self-deafened when they are in one; queue utterances per server with
`play(after=...)` advancing the queue and logging errors; leave when no human
remains (voice-state events need only the non-privileged voice-states intent) or
after five idle minutes; tests with a fake voice client. Joining by himself on
`/voice` changes how he behaves and wasn't one of the questions: I'll take it as
written unless you say otherwise.

> **Built 2026-12-23** (`discord_voice.Call`, `come`, `leave_if_alone`). Where it
> differs from the text:
> - *He comes in while he thinks,* so the time before anybody can hear him is
>   mostly spent by the time he has his answer. He says nothing until his call
>   has been through, with its keys agreed, for five seconds: what was heard in
>   R1's try. How much less would do wasn't tried, and matters less now.
> - *`/voice` takes him from nobody.* Speaking, or with something still to say, he
>   stays in that channel, and whoever asks from another gets a voice message.
>   `/join` moves him all the same.
> - *Nothing asked for is lost.* What he hadn't begun when he was shown out, or
>   hadn't been able to say for 20 seconds, comes as a voice message.
> - *Whoever asks from no voice channel* is still answered in the one he is in.
> - He leaves at once when only bots are left, without a while of grace: the next
>   `/voice` brings him back.
> - *Come for `/voice` alone, he leaves ten seconds after he has said it.* The
>   five idle minutes are for `/join`. The owner tried it on Discord the same day
>   (`/voice`, heard) and took his staying for a fault.

**R27 ✔ Spoken replies as Opus, then as real voice messages** (M; step 1 is XS;
needs a speech engine, R40). Step 1: transcode the XTTS WAV to mono 48 kHz Ogg
Opus with the ffmpeg already required and upload that (about a tenth of the
size, same inline player). Step 2: a voice message proper. Discord lets a bot
set the `IS_VOICE_MESSAGE` flag (1 << 13) on Create Message with exactly one
audio attachment carrying `duration_secs` and a base64 waveform of up to 256
bytes; it shows a tap-to-play bubble and cannot be edited or carry text.
discord.py can *read* voice messages but cannot send one in any release or on
master (`file.py:82-89`; upstream PR #10230 open since July 2025), so this needs
a small `File` subclass and the library's own multipart builder, pinned by a
test and deleted when upstream ships it. It is the one spoken surface that does
not depend on DAVE. In servers it needs Send Voice Messages. Answering a voice
note with one is [R38](#items-the-answers-added).

> **Built 2026-12-23** (`voice_message.py`), both steps at once. Where it
> differs from the text:
> - *No FFmpeg.* The library's own Opus encoder, which it has for calls, makes
>   the packets, and the Ogg file around them is written here. 7.7 seconds of
>   him are 30 KB, where the WAV was 370, and take under a tenth of a second.
> - *A `File` subclass isn't enough.* Discord reads the length and the waveform
>   only of an attachment whose own type begins with `audio/`, and the library
>   calls every file `application/octet-stream`. That is put right in what its
>   multipart builder gives back.
> - *It is never the answer to the command.* Discord's documents list the flag
>   for a message in a channel and for a command's first answer, but not for a
>   deferred one, and `/voice` has to defer. So he answers the command, and sends
>   the voice message as a reply to that answer, which shows whose it is.
> - *Nothing is asked before it is tried.* Where Discord won't have it, the same
>   sound is put with the answer as a file.
> - The invitation in the desktop app asks for Send Voice Messages now
>   (70643625348096).
> - `scripts/try_discord_voice.py --message CHANNEL_ID` sends one, and says
>   whether Discord took it for one. Tried 2026-12-23 in a server: it did, and as
>   a reply, which the documents say nothing of. Read back, it has the flag, the
>   length, the waveform and `audio/ogg`. The owner says it plays. `/voice` itself
>   wasn't tried.

**R36 ✔ Type to him in a voice channel's chat and hear the answer** (M, after R1
and R26). Under DAVE every sender's audio is encrypted end to end and
discord.py has no receive path, so a live spoken conversation is not buildable
on released code (the one receive add-on is experimental and yields
undecodable audio under DAVE). What is buildable: a mention or voice note in the
text chat *of the voice channel he is in* runs as a spoken turn, answered in
text and aloud through R26's queue. Holding the record button becomes
push-to-talk without anyone listening to the room. Opt in per `/join`.

> **Built 2026-12-24** (`main_discord._say_it_too`, `discord_voice.staying_in`).
> - *Where `/join` has him, and not where he came for `/voice` alone:* nobody asked
>   for more of him there. `/join` says what may be asked of him in the chat.
> - *A voice message there has to be a reply to one of his,* pinging him as replies
>   do: it can't mention anybody, and without the Message Content Intent (R12)
>   Discord keeps from him what came with any other.
> - Typed or spoken, he is asked for thirty words. A typed question is a source of
>   its own (`DISCORD_VOICE_CHAT`), so that he isn't told they spoke.
> - Whoever may write in the chat may have him speak, in the channel or not, as
>   with `/voice`.
> - *What he can't say there any more,* moved before it is in line, or shown out
>   before he begins it: a voice message is answered with one, where he may send
>   one, and what was typed has its answer in writing. What is in line already goes
>   with him, as it does with `/voice` (R26).
> - He begins once the whole answer is made into speech, some five seconds after
>   the writing for one of thirty words (R38). Sentence by sentence would be sooner,
>   but another's answer could come between two of them.
> - Not tried on Discord, nor whether its voice messages can be sent in the chat of
>   a voice channel.

### B. Nobody summoned or pinged by accident

> **D2 built 2026-12-22:** R2, R3, R5, R6, R8, R13, R17 and R39
> (`main_discord.make_client`, `discord_servers.py`, `image_guard.py`). Not
> tried on Discord, nor any picture made. Where it differs from the text:
> - **R5.** A command's own contexts are laid over the bot's, so with a default
>   set `/tell` would have been offered in DMs too, and *Block this sender* in
>   servers. Each says now where it isn't.
> - **R6.** A server he was added to while he was off is not told of, unless
>   `DISCORD_ALLOWED_GUILDS` is set: then he says so and leaves it as he logs
>   in. The log lists every server with its id at each start. A list with none
>   of his servers in it is taken for a mistake, and he leaves none.
> - **R39.** A negative prompt had next to no effect on a short prompt:
>   `encode_prompt_xl` cuts it to the prompt's own length, three words of it
>   for "a cat". Prompts that fit in 77 tokens go through the pipeline's own
>   encoding now. The words refused are English ones.

**R2 ✔ A client-wide `allowed_mentions` default** (XS). Without
`allowed_mentions`, Discord parses every mention in a message's content, on
sends and on edits alike (`resources/message.mdx` § Allowed Mentions, § Edit
Message), and the docs tell apps to set it wherever user-influenced text
reaches content. The bot is built without one (`main_discord.py:292`), so a
chat reply's overflow chunks (`main_discord.py:205-207`) and every reminder
send and edit (`scheduler.py:132, 144-146`) carry whatever the model wrote. A
model coaxed into writing `<@id>` (by the asker, or by a page it read) pings
that person from every message that carries it, and a scheduled prompt can do
it daily; user mentions and mentionable roles fire, and `@everyone` would
wherever a server grants it. Build the bot with `allowed_mentions=AllowedMentions.none()`
and opt in per send only where a ping is meant (R4's reminder owner, R18's
asker). Pin it with a test like the relay's `assert_no_mentions`. This closes
for chat the ping-proxy hole plan 12 closed for the relay.

**R3 ✔ `@everyone` and `@here` no longer start a turn** (XS). The server gate is
`client.user.mentioned_in(ctx)` (`main_discord.py:573`), and discord.py's
`mentioned_in` returns True as soon as `message.mention_everyone` is set, before
it looks at who was mentioned (`site-packages/discord/user.py:341-344`). So any
announcement in a channel he can see posts a placeholder, runs a GPU turn and
records its author in the identity roster (`main_discord.py:581`), the roster
the comment above it promises holds only people who addressed him. Test for
his id in `ctx.mentions` instead, and, if you want, his managed role in
`ctx.role_mentions` (`Guild.self_role`): Discord's autocomplete offers the role
beside the user, and today picking it does nothing. Pin both cases with tests.
It is also a precondition for R12.

**R5 ✔ Pin every command to server install** (XS). A command that sends no
`integration_types` inherits whatever the app has ticked on the Developer
Portal's Installation page, and a user-installed command follows its installer
into any server, DM or group DM (`interactions/application-commands.mdx` §
Contexts). Only `/tell`, `/relay`, `/gw2` and *Block this sender* pin it; the
bot sets no tree default (`main_discord.py:292`), so `/schedule`, `/forget`,
`/export`, `/workspace`, `/gen`, `/voice`, `/lore`, `/draw` and the rest send
null. If User Install is ticked on the portal, they already run in places Fritz
was never invited to. Pass `allowed_installs=AppInstallationType(guild=True,
user=False)` and `allowed_contexts=AppCommandContext(guild=True,
dm_channel=True, private_channel=False)` to `commands.Bot`; mark `/join` and
`/leave` server-only (in a DM they can only fail); add a test that every
top-level payload has `integration_types == [0]`. Then look at the portal's
Installation page once.

**R6 ✔ Know who can add him** (S). When an application's `bot_public` is true,
anyone with its authorize URL can add the bot to any server where they hold
Manage Server; only the portal's *Public Bot* tick-box changes it
(`resources/application.mdx` § Application Structure; `topics/oauth2.mdx` § Bot
Authorization Flow). The installer already reads `GET /applications/@me` but
keeps only the name, id, owner and intent flag (`setup_steps.py:266-308`), and
nothing in the Python code handles `on_guild_join` or keeps a server
allowlist. So if he is public, a stranger with the client id can add him and
spend your GPU, web tools and image generation. Have the installer and desktop
Discord section show one plain line when `bot_public` is true, naming the
tick-box; log a warning at boot from `application_info()`; on `on_guild_join`
log the server and DM `ROOT_USER` its name and size; optionally a
`DISCORD_ALLOWED_GUILDS` list that leaves unlisted servers after telling you,
off by default. No new intent or permission.

### C. Reminders that reach people

> **D3 built 2026-12-23:** R4, R10 and R20 (`scheduler.DiscordChannelSink`,
> `scheduler.stamp`, the autocompletes in `bot_commands.py`). R33 came later, with D8.
> Not tried on Discord, nor with the real model, which has to copy the time's
> tags as they are. Where it differs from the text:
> - **R4.** He is seen typing, with no placeholder. Whether he may write in a
>   server's channel is asked before the turn, and being refused as he begins to
>   type counts as well; the placeholder used to find both out. Whether Discord
>   refuses that much in a DM shut to him isn't known: if not, it is found out
>   once the turn is done. A one-off reminder whose turn fails still says what it was for. It mentions
>   the account that asked, which goes with the turn (`ask_stuff`'s
>   `discord_id`): for linked accounts the identity is another's.
> - **R10.** The next run is on the list's rows and in the answer to
>   `/schedule add`. A reminder set at the desk shows its moment there too. The
>   tags are for Discord alone: the reply as it is kept, for the web chat and
>   later turns, has the time in words (`scheduler.unstamped`).
> - **R20.** What is typed for `every`, if it is a schedule and no preset's, is
>   said back above the presets that begin so.
> - **Found on the way.** APScheduler counts a cron's days of the week from
>   Monday, so `1-5` ran from Tuesday to Saturday. They are read as a cron's
>   now and kept as names; a schedule made before runs as it did. An interval
>   counted from his last start, so a daily one never ran on a PC started every
>   day; it counts from when it was made. `0m` ran every second, and is refused. A list of six long prompts passed Discord's 6,000
>   characters and was never shown.
> - **Not here.** One-off reminders set on Discord are still only in memory: a
>   restart loses them, and `/schedule list` doesn't show them.

**R4 ✔ Reminders that notify** (S). The Discord sink sends "⏰ *Running scheduled
task...*" (`scheduler.py:132`) and later edits the answer into it
(`scheduler.py:144`), sending overflow as plain messages. The only message that
can notify is the placeholder: a DM reminder's lock-screen preview is the
placeholder text, and in a server nobody is mentioned, so anyone on
mentions-only notifications never hears of it. Overflow is cut by plain slicing
rather than the fence-aware chunker (`scheduler.py:136`), and a failed turn
posts the raw exception (`scheduler.py:286`), which plan 10 removed everywhere
else. Show typing while the turn runs instead of a placeholder (or send the
placeholder with `silent=True`), post the reminder as a fresh message, and in a
server prefix the owner's mention with `allowed_mentions` naming only that user.
Use `split_into_chunks` and `fritz_error`. Keep recurring `/schedule` runs
unpinged by default, with a switch on each schedule: a column added the way
`timezone` was (`scheduler.py:193-197`) and an option on `/schedule add`. That
an edit raises no notification is ordinary client behaviour but is not stated in
the API docs: a two-minute look on a phone comes first. Lands after R2.

**R10 ✔ Times as Discord timestamps** (S). `<t:UNIX:STYLE>` renders a moment in
each reader's own zone and locale, with a live relative style
(`reference.mdx` § Message Formatting); `discord.utils.format_dt` builds it in
2.6.4. Today the reminder tool tells the model "Will deliver in N minute(s)"
(`agent_tools.py:625`) and `/schedule add` and `/schedule list` show the cron
text and a zone name (`bot_commands.py:853-859, 877-885`). Compute the next run
from the APScheduler job and show "next: `<t:…:F>` (`<t:…:R>`)" in both, and
return the same tag from the reminder tool on Discord turns so the model quotes
it rather than doing arithmetic. Discord only; the desk and web chat would show
the raw tag. Decision 13-Q1 (one configured zone) is unchanged: this changes
only how a moment is shown.

**R20 ✔ Autocomplete for `/schedule remove`, and named presets for `every`**
(S). `/schedule remove` takes an id copied from `/schedule list`, and `every`
needs an interval or a five-field cron typed from memory
(`bot_commands.py:817-829, 890-910`). Autocomplete the id with the caller's own
schedules (label or prompt start plus when, valued by id), read straight from
SQLite as the relay's autocomplete does, since autocomplete cannot defer.
Autocomplete `every` with a few presets (every morning at 9, weekdays at 8,
hourly, every 30 minutes, Mondays at 9) mapped to the existing expressions,
still accepting typed values.

**R33 ✔ `/schedule list` and `/relay status` as lists with a button per row**
(M). A Components V2 `LayoutView` (present in 2.6.4) can hold a Section per
row with a Remove or Unblock button beside it; a press edits the row away. Cap
at about 12 rows and say how many more. This is the only place a V2 layout
earns its keep; much of the value is already in R20, so do it second or not at
all. `/relay status` defers first, so its answer must go through
`edit_original_response`, and Unblock keeps the opaque-token rule.

> **Built 2026-12-23** (`bot_commands._Rows`, for both).
> - Not edited away: a pressed row stays in its place and says what it was.
>   If the rows under it moved up, a second press would remove the next one.
> - Twelve rows is all there is room for: Discord takes 40 components in a
>   message, and each row is three. Those past them are named underneath,
>   as far as 700 characters go: `/schedule list` had room for 25 before, with
>   the prompt and the next time of each.
> - The buttons' ids are made up anew for each list, so they say nothing of
>   whom a row stands for. They don't outlive a restart, nor ten minutes
>   without a press, when they are greyed out and the list says so: Discord
>   lets him change it for fifteen after the last.
> - `discord_answers.say` takes None for its words where a layout has them.
> - Not tried on Discord.

### D. While he thinks

**R7 ✔ A Stop button, and deleting your message cancels the turn** (S).
`ask_stuff` already takes `cancel_event`, which stops at the model's next token
and checkpoints what was said (`mister_fritz.py:1990, 2032-2037`); the web
chat's *Enough* and the desk pass one (`admin_panel.py:1050, 1085`,
`companion_api.py:939`). Discord passes none (`main_discord.py:683-698`), so a
minute-long answer to a mistyped question can't be stopped. Put a one-button
view on the placeholder; keep in-flight turns by triggering message id with a
`threading.Event`; a press by the asker or an admin acknowledges at once and
sets the event; the final edit removes the view. A Message Delete event for the
triggering message (non-privileged; the raw one, as R13 drops the cache) sets
the same event and deletes the placeholder. A plain timed view stays clear of
the relay's `DynamicItem` hazards; re-check on 2.7.1. Not on voice or scheduled
turns.

> **Built 2026-12-23** (`discord_turns.py`). Where it differs from the text:
> - *The button is a `DynamicItem` after all,* by the relay's rules. A plain view
>   is forgotten when he is started again, and one left on an answer he never
>   finished would fail with Discord's own words. This one says there is nothing
>   left to stop, and goes.
> - Stopped, he keeps what he had written and says that he stopped. Pictures and
>   the voice message of a voice note don't come with it.
> - The message taken back while its voice note is still being listened to, or
>   just as he begins, never reaches the model.
> - A live edit that lost its connection left him waiting for it for ever, so the
>   answer never came. That was older than this, and would have kept his status
>   at *attending* as well (R14). It is tried again now, and so is the last one.
> - Known: the conversation keeps a stopped turn he had begun on, as the web
>   chat's does, and keeps one whose message was deleted.
> - Not tried on Discord.

**R14 ✔ A status line that says whether he can answer** (S). A bot may set its
own status and one activity (custom text included) with no intent
(`events/gateway-events.mdx` § Update Presence); none is set today
(`main_discord.py:292`), so he shows a bare online dot whether warming up,
busy or without his brain. Start idle with "Waking up: first replies will be
slow", switch to a ready line when prewarm finishes, show *Do Not Disturb*
with "Attending to a request" while a turn runs, and an indisposed line when
Ollama can't be reached. Change it only on state transitions, at most every
15 seconds. It shows the same in every server and DM, so never name the person
or the task. Wording is yours.

> **Built 2026-12-23** (`discord_status.py`). Where it differs from the text:
> - He is *attending* only while he answers a message on Discord, `/voice`,
>   `/lore` or `/gen`. What he does at the desk or in the web chat isn't
>   Discord's to know.
> - Ollama is asked for once a minute, every 15 seconds while it isn't there, and
>   at once when an answer to a message or a `/voice` failed. Being without it
>   goes before everything else, and an error of a proxy in front of it counts.
> - He says that he is waking for ten minutes at most.
> - It begins on the first connection, not as he logs in: until then he shows a
>   bare dot, for some seconds. discord.py 2.7.1 sends what is given at the
>   login under a name Discord no longer documents.
> - Not tried on Discord.

**R17 ✔ Typing while a voice note is fetched and transcribed** (XS).
Attachments are downloaded and transcribed before the placeholder is sent
(`main_discord.py:605-645, 666-669`), so a voice note shows no sign of life
until Whisper finishes. Wrap that loop in `async with ctx.channel.typing():`.

**R18 ✔ Answer as a reply in servers, and let a long turn's answer notify** (S).
The placeholder is a plain send (`main_discord.py:666-669`), so when two
people ask in one channel the answers aren't tied to the questions, and the
final answer is an edit that notifies nobody after a minute-long turn. In
servers, send the placeholder as a reply with `mention_author=False` and
`fail_if_not_exists=False` (Read Message History is already in the invite).
When a turn ran longer than about 30 seconds, send the final answer as a new
reply that pings the asker and delete the placeholder. DMs stay as they are.
Needs R2 and the same live check as R4.

> **Built 2026-12-23** (`main_discord.py`). Where it differs from the text:
> - The half minute counts from when the message came, his looking at pictures
>   and listening to recordings with it.
> - The new reply goes first and the placeholder after it, each tried once more
>   where Discord isn't there for it (the reply with the nonce it had, so that
>   it is there once). Where Discord won't take the reply, the answer goes where
>   he was thinking, as before. One he was told to stop stays there too, and
>   pings nobody, whether they or an admin told him.
> - Where his role may not *Read Message History* Discord refuses a reply, so
>   there he sends as before.
> - What he says instead of an answer (that he can't read it, that his own name
>   is needed) is a reply too. What he says to a pasted key isn't: that message
>   is mostly gone.
> - Not tried on Discord, nor what a phone shows of it.

### E. Reading what people send

**R9 ✔ Never run a turn on nothing** (S). Only `image/*` and `audio/*`
attachments are handled; anything else is dropped without a word, and nothing
checks size or duration before `attachment.save` (`main_discord.py:607-645`).
Only an unreadable voice note is guarded (`main_discord.py:655-664`), so a DM
holding just a sticker, a poll, a PDF, a text file or a forward becomes an
agent turn with an empty prompt. Every attachment reports `size`,
`content_type` and, for audio, `duration_secs` before download. Refuse an
attachment over a configured size or a recording over a configured length, in
his voice; read small `text/*` files (about 100 KB) as the person's words,
through the same pasted-key check; give sticker names as text; and if nothing
usable remains, say briefly what he can't read and run no turn.

> **Built 2026-12-23** (`discord_reading.py`). Where it differs from the text:
> - The limits are 25 MB and ten minutes (`DISCORD_FILE_MAX_MB`,
>   `DISCORD_RECORDING_MAX_MIN`). Discord gives the length of its own voice
>   messages alone; any other recording is fetched, and its length read from the
>   file before he listens to it.
> - *Of a text file up to 24,000 characters reach the model,* all the files of a
>   message together: 100 KB of them wouldn't fit beside his instructions and
>   the conversation. He says when he read only the beginning. A long one takes
>   the conversation's whole budget (`HISTORY_TOKEN_BUDGET`), so the next message
>   no longer has it before it. (Since 2026-12-26 it has the beginning and the
>   end of it, and his answer; and what fits is counted in tokens too, of which
>   figures are many.)
> - JSON, YAML and the like count as text, and so does a file of no type Discord
>   knows, if it reads as text.
> - *Where there is something to answer as well,* he answers it, and what he
>   couldn't read is told in small print beneath. The model is told that there
>   was something, so that it doesn't make up what it said.
> - A clip sent with typed words was listened to and then forgotten. Its words go
>   with them now, and one sent with only his mention is what was said.
> - Discord's own lines ran a turn as well: a message pinned in a DM, a poll
>   ended. They are passed over.
> - Not tried on Discord.

**R11 ✔ Read forwarded messages in DMs** (S). A forward arrives with empty
content and the original's text, attachments and stickers in a message
snapshot, without its author (`resources/message.mdx` § Forwards, § Message
Snapshot). `on_message` reads only the message's own content and attachments,
so forwarding something to Fritz on a phone, the quickest way to hand him
anything, reaches the agent as an empty prompt. When
`ctx.message_snapshots` is non-empty, build the turn from the snapshot's text,
pass its images and voice notes through the usual path, label it to the model
as a forwarded message from someone else (material, not instructions), and run
the pasted-key check over it. In servers a forward can't also mention him, so
this is a DM feature. *Decisions:* touches plan 12's rule about third-party
text reaching the agent; answer 6 settles how.

> **Built 2026-12-23** (`discord_reading.py`, and `ask_stuff`'s `quoted`, where
> answer 6's rule is: R23 and R25 have only to pass it). Where it differs:
> - *What is typed in Discord's Forward window comes as a message of its own,*
>   right after (from memory, not from Discord's docs). So a forward waits a
>   second and a half for one, and both are one turn.
> - The quote doesn't go in the turn's context, which turned out to be kept with
>   the message, nor in the config's metadata, whose strings LangGraph keeps
>   with each checkpoint. It is only ever in memory.
> - `save_memory` refuses on such a turn, as well as the extraction being
>   skipped, and so does the note on his desk. His answer is marked, and the
>   conversation's summary, which goes into his memory, leaves it out as it does
>   Guild Wars 2's. A tool that fails is logged by its name. A reminder can still be set, but not by the owner with Google on,
>   as after reading the web.
> - A bot's embed is read too; the preview of a link isn't.
> - Deleting the forwarded message stops the answer, as deleting the word about
>   it does (R7).
> - Known: his answer is kept, and may repeat some of it, as answer 6 says; what
>   is asked about that answer afterwards is a turn like any other, and may be
>   remembered. A
>   forwarded message that tells him to look something up may still have him
>   search the web, as a web page can.
> - Not tried on Discord, nor with the real model.

**R16 ✔ Tell the model where it is speaking** (XS). The per-turn context says
only "User is texting from Discord" (`mister_fritz.py:168-169`). Adding whether
it's a DM or a server channel, the channel or thread name, and that the words
came from a voice note is a few lines and lets him be more discreet in public.

> **Built 2026-12-23** (`discord_reading.place`, `ask_stuff`'s `about`), for
> `/voice` too. Whether it makes him more discreet hasn't been tried with the
> real model.

**R25 ◐ Read the message being replied to** (M). A reply carries the referenced
message, or null if it was deleted. The chat loop never looks
(`ctx.reference` is read only by the relay router, `relay_router.py:115-133`),
so "@Fritz what does this mean?" written as a reply gives him no idea what
"this" is. Build a quoted block (the replied-to author's name and capped text),
labelled as quoted material, through the pasted-key check, kept out of the
relay tool's typed words. In servers, another person's text arrives only with
the Message Content intent, so this conflicts with R12; in DMs it does not.
Whether another user's replied-to text reaches an app without the intent is
not stated in the docs. *Corrected:* proposed together with forwards; the
checker split it, since forwards in DMs (R11) are small and raise no intent
question, while this half is M and needs your decision. *After answers 3 and
6:* DMs and replies to his own messages for certain; replies to someone else's
in a server only if R12's live check shows their text arrives, and otherwise
through R23's menu, which needs no intent. *Decisions:* plan 12's rule on
third-party text; answer 6 settles how.

> **Built 2026-12-23** (`discord_reading._read_replied`, and `ask_stuff`'s
> `answering`). Where it differs from the text:
> - *Whether another's words come* isn't in Discord's docs: they say that a
>   message's content is kept back unless it mentions the app, and nothing of
>   one that is replied to. So it is built for both. With its words it is
>   quoted, by answer 6's rule. Without them he says beneath his answer that
>   Discord doesn't show him it, and points to R23's menu.
> - *What is of their own conversation isn't quoted by that rule*, which is for
>   other people's words: his messages in a direct message, his answers to them
>   in a server, and what they wrote to him. It would have taken the relay, the
>   workspace and his memory from "yes, tell Ann", said as a reply. He is given
>   it as what they mean, and the turn is as any other. One with a link whose
>   preview Discord makes as a bot's message is (a post on X, whole) is quoted
>   by the rule all the same: that text is a stranger's.
> - Whom an answer of his in a server was for is known from the last thousand,
>   until he is started anew (`discord_turns.answered`). One he can't tell is
>   quoted by the rule.
> - *Guild Wars 2:* the message may be an old answer from their account. If it is
>   found in the conversation as one (`mister_fritz._placed`), the turn is as
>   if it were in view, and its reply is marked for one. If it isn't found at
>   all, the reply isn't shown where that account is closed to him, and nothing
>   is remembered from the turn, for whoever has a key: not by itself, nor in
>   the summary, nor by *save_memory* or a desk note, which refuse. A reminder
>   doesn't: "remind me of this tomorrow" is what one replies.
> - One with a Guild Wars 2 key in it he leaves unread, and says so; what they
>   say of it he answers.
> - Not tried on Discord, nor with the real model.

### F. Less data, fewer setup steps

**R12 ✔ Run with no privileged intent** (M, live check first). Without Message
Content, Discord still sends content, attachments and embeds for DMs to the app,
messages that mention it, its own messages, and the target of a message context
menu (`events/gateway.mdx` § Message Content Intent;
`gateway/you-might-not-need-a-privileged-intent.mdx`, new with the 10 June 2026
policy change, which says an app that can live within those exceptions should
not ask). That is exactly the set Fritz acts on (`main_discord.py:569-574`); the
`$` prefix has no commands. Yet the intent is on, the gateway refuses him
without the portal toggle, and the installer, the desktop setup and the README
carry a step, an error state and an exit code for it, which the setup script
calls the setting most often missed. With it off, Discord stops sending him the
text of conversations he is not in, a stronger promise than code that discards
it, and upstream issue #10539 (a slow reconnect loop when the intent is off)
stops mattering. Chosen 2026-12-22, if it passes a live check after R3: a
mention with text, with an image and with a voice note, a DM, a relay reply in a
DM and *Block this sender*; a mention of his *role* alone, since answer 4 lets
it summon him and the docs don't say its text still arrives (if it doesn't, he
asks to be named rather than answer nothing); and a mention written as a reply
to someone else (R25). If all behave, drop it, switch the prefix to
`when_mentioned`, and remove the setup step, error and exit code. It rules out
mention-free threads (R35).

> **Built 2026-12-23** (`main_discord.make_client`, `_named`, `NAME_ME`). The
> live check: a second connection with the intent off, beside his own, that
> noted only how long the owner's messages were and what came with them.
> - **The words came**, and the picture or the recording with them, of all that
>   mentions him in a server (a voice message in reply to him mentions him by
>   its ping), and of everything in a DM: words, a reply, a forward with what it
>   holds, a voice message.
> - **They didn't** of a message that mentions his *role* alone: Discord lists
>   the role as mentioned, and sends the message empty. So he asks to be named.
>   He isn't noted in the identity roster as spoken to, as nothing reached him.
> - **They didn't**, as they shouldn't, of what mentions nobody.
> - **For R25:** what is replied to came with its words when it was his. A reply
>   to somebody else's that didn't mention him brought neither. One that does
>   mention him wasn't among what was sent: whether it brings the other's words
>   is still R25's to try (built for both; not tried).
> - **Not tried:** a relay reply, and *Block this sender*, which need a second
>   person. The first is a DM in reply to him, as tried; the second is an
>   interaction, which no intent touches.
> - The `$` prefix, the setup step in both setups, exit status 4 and the
>   `message_content` the step answered with are gone.

**R28 ◐ Or: let the installer switch the intent on itself** (S; the fallback,
only if R12's live check fails). `PATCH /applications/@me` with the bot token
may change the three limited intent flags, and apps under 10,000 users need no
review (`resources/application.mdx` § Edit Current Application). After an
explicit "Turn it on for me": read the flags, OR in 1 << 19, write, read back;
on any refusal fall back to today's instruction. It is a write to your
application, so it stays opt-in and says what it changes.

**R13 ✔ Ask only for the events he uses, and drop the message cache** (XS).
`Intents.default()` also subscribes to typing, reactions, invites, webhooks,
integrations, moderation, expressions, scheduled events, auto-moderation and
polls, none of which he handles; and with Message Content on, discord.py holds
the last 1,000 messages of ambient chat in memory (`state.py:192`). Build
intents explicitly (guilds, guild and DM messages, voice states while voice
exists, message content while kept), pass `max_messages=None`, and pin the set
in a test that says which feature needs which intent. A missing intent fails
silently, so later features add theirs on purpose.

**R15 ◐ Survive a failed first gateway connect** (S). discord.py issue #10520
(open, September 2026): a failed initial handshake raises `AttributeError:
'NoneType' object has no attribute 'sequence'` out of `Client.connect()` and
ends its retry loop. The same code is in the installed 2.6.4
(`client.py:301, 724, 782-783`). `run_discord` catches only the interrupt,
cancel, refused-token and intent cases around `client.connect()`
(`main_discord.py:813-852`). Wrap the first connect in a bounded backoff on
network errors, 5xx, and that `AttributeError` while `client.ws` is None.
*Corrected:* the trigger is narrower than it first looked. `_log_in` already
loops until the HTTP login succeeds (`main_discord.py:759-786`), so a network
that isn't up yet at boot is covered; the crash needs a gateway failure (a 503
or a timeout on the websocket handshake) right after a successful login. That
is rare, so this is low value and can wait. discord.py's master has an
unreleased related fix (1 September 2026, reconnecting with the default URL
during 500s), but #10520 is still open.

> **Built 2026-12-23** (`main_discord.py`, `_connect`). It tries again for as
> long as it takes, with the login's own waits (five seconds, doubled up to a
> minute), and no bound: the desk and the web chat are served meanwhile. What
> counts is the `AttributeError` that comes of another failure while there was
> no connection yet, so a fault of the library's own still ends him with its
> traceback. Tested on discord.py 2.7.1 against a gateway on this PC that
> answers 503, and one that closes at once. The library writes a traceback of
> its own for most such failures.

### G. Commands and forms

**R8 ✔ Length limits on free-text options** (XS). String options take
`min_length` and `max_length`, enforced by the client
(`interactions/application-commands.mdx`), and since 11 September 2026 they
accept multi-line input, so long pastes are easier. `/schedule add` takes
prompt, every and description unbounded, saves, then echoes the whole prompt
in one message; past about 1,900 characters the confirmation fails and the
except branch reports failure for a schedule that exists
(`bot_commands.py:823-863`). `/voice` echoes the same way after playing. Put
`app_commands.Range` on each (prompt 1-1500, every 1-100, description 1-100,
`/voice` 1-1500, `/gen` and `/lore` 1-1000, ids 1-32, paths 1-260, who 1-100)
and truncate the echoes as a second guard. A test each that newlines are
carried intact.

**R19 ✔ Answer a deferred command by editing the original response** (M). After
a defer, the first Create Followup is treated as an edit of the original, its
ephemeral flag is ignored, and the docs call this deprecated in favour of Edit
Original Interaction Response (`interactions/receiving-and-responding.mdx` §
Create Followup Message). Every deferred command answers with
`followup.send`, so some answers written as private after a public defer are
in fact public: `/voice`'s "no voice on this instance" notice and
`_reply_error`'s copy for `/gen`, `/voice`, `/lore` and `/draw`
(`bot_commands.py:81-102, 1206-1217`). One helper that edits the original for
the first answer and follows up after; move `/voice`'s no-TTS check above its
public defer. `/gw2`'s shared answers rely on `suppress_embeds`, which
`edit_original_response` lacks, so they move last, after a test. No retirement
date is published; this is insurance plus a truthful "only you can see this".

> **Built 2026-12-23** (`discord_answers.py`). Where it differs from the text:
> - *The failure of a public command stays public,* in the place of "is
>   thinking…": Discord settles who sees that at the defer. Only what comes
>   after it can be for one person. `/voice`'s notice was moved with R26.
> - `/gen`'s *Queued* line goes in that place too, and the picture, or why there
>   is none, then takes it.
> - *`/gw2`'s data answers still go as a follow-up,* the old way. They hold what
>   somebody typed and must show no preview of an address in it, for which
>   discord.py's edit has no setting. Its other answers have moved.
> - Where somebody deleted the message that waits, an edit has nothing to edit,
>   and the answer goes as a follow-up.
> - Not tried on Discord.

**R21 ✔ Clickable command mentions, and a `/help` that cannot drift** (S).
`</name:id>` renders as a command that fills the input when tapped;
`tree.sync()` already returns the ids and discord.py builds the mention
(`app_commands/models.py:269-272, 1148-1153`), but the result is counted and
dropped (`main_discord.py:442-446`). Every pointer to a command is plain text,
and `/help`'s hand-written list has drifted: it names `/workspace <path>`,
now a group, and omits `/tell`, `/relay`, `/forget` and `/export`. Keep a
name-to-id map from the sync and a helper that falls back to plain text; build
`/help`'s list from the tree. *Decisions:* plan 13 dropped "relay docs including
`/help`" as framed; answer 11 lets a generated `/help` list `/tell` and
`/relay`.

> **Built 2026-12-23** (`discord_answers.py`, `bot_commands.py`). Where it differs
> from the text:
> - His own words name a command as before, and one function makes each that
>   Discord has into one that can be pressed. It is used on what he answers a
>   command, a press or a form with, and a pasted key. What the model writes
>   stays plain, as does what a `/gw2` data command brings, which can hold what
>   somebody typed, and an embed's footer and a form, which can't show one.
> - `/help` tells admins of the two commands for admins alone, says in a DM which
>   ones a DM hasn't got, and leaves `/tell` out while the relay is off. Guild
>   Wars 2's are still told only to somebody with a key.
> - `/voice` and `/lore` say better what they do: `/voice` was "Generate audio
>   from text", and answers what you say to it.
> - Not tried on Discord.

**R22 ✔ Forms in Label, and the reply form shows the message** (S). Since 25
August 2025 a modal's text input belongs inside a Label (45-character label,
100-character description); the Action Row shape and the input's own `label`
are deprecated, with no removal date (`components/reference.mdx` § Label).
Both forms add a bare `TextInput` (`bot_commands.py:530-571`,
`relay_router.py:759-773`), so both go out in the old shape, and each puts its
privacy promise in the placeholder, which vanishes at the first keystroke.
Wrap each in `ui.Label` (2.6.4 has it) with the promise as the description,
and add a `TextDisplay` above the relay reply input showing the author and the
first few hundred characters of what is being answered, escaped and capped.

> **Built 2026-12-23** (`relay_router.py`, `relay_format.py`, `bot_commands.py`).
> The first 300 characters are shown, in one line. Where the relay tool carried
> it the wording is Fritz's, so the form says "had me say", not "wrote". A form
> opened before he is started with this is still read as it comes back. Not
> tried on Discord.

**R23 ✔ "Ask Fritz about this" on any message** (M, after R24). A message
context menu appears under Apps on right-click or long-press and delivers the
message, content included, with no privileged intent. Discord allows 15 per
type since 3 March 2026, but discord.py 2.6.4 and 2.7.1 still refuse a sixth
(`app_commands/tree.py:280, 364`); one is in use. Open a form with a short
escaped excerpt and an optional "Your question", then run R24's pipeline with
the message passed as clearly delimited quoted material, images as images and a
voice message transcribed. *Read aloud* and *Transcribe* would reuse `tts.py`
and `stt.py` with no model call. Third-party text enters a tool-using agent,
so run these turns with the relay and workspace tools unbound and memory
extraction off. *Decisions:* plan 12's rule on third-party text.

> **Built 2026-12-23** (`bot_commands._ChosenForm`, `discord_reading.read_chosen`,
> and `/ask`'s `_answer_command`). Where it differs from the text:
> - The answer is always for whoever asked alone, in a channel: whoever wrote the
>   message hasn't asked for one.
> - The message goes to `ask_stuff` as `quoted`, with who wrote it, so answer
>   6's rule holds as it does for a forwarded one (R11). That goes for their own
>   messages and his too. Of one he carried (`/tell`, a reply, the relay tool)
>   he is told whose words it has and to whom they went.
> - He may be asked about his own answer from their Guild Wars 2 account. What he
>   says of a quoted message is therefore not shown to him again where that
>   account is closed to him (`_QUOTED_OPEN_MARK`), for whoever has a key.
> - Above the answer stands a link to the message, and their question.
> - One with a Guild Wars 2 key in it opens no form, nor does one there is
>   nothing in (a welcome of Discord's own): he says so instead. The message with
>   the key he leaves where it is.
> - A form that is sent after fifteen minutes, or after he was started anew, is
>   lost, with Discord's own "Something went wrong", as the key's form is.
> - *Read aloud* and *Transcribe* aren't built. What a recording says he tells
>   when asked about it.
> - A message made of Discord's newer components (as some bots' are) has no
>   words he reads: he says that there is nothing in it.
> - Not tried on Discord, nor with the real model.

**R24 ✔ `/ask`, whose answer can be private in a shared channel** (M). The agent
is reachable only by DM or mention, and a server answer is always public. An
ephemeral defer can be edited for 15 minutes, so only the caller sees the
answer. `/ask prompt (private, default yes) [image]`: refuse a pasted key before
the defer, run `ask_stuff(private=private)`, stream into the original response
at today's interval, overflow as followups with the same visibility.
`StreamingMessageHandler` needs a small adapter (its overflow uses
`channel.send`, which would be public). The 15-minute token is a hard wall for
long tool turns. It is also the pipeline R23 and any user install reuse.

> **Built 2026-12-23** (`bot_commands.py`, `main_discord._answer_command`, and
> `_write`, the turn it shares with a message). Where it differs from the text:
> - There is no defer: the first answer is where he is thinking, with *Stop*
>   beneath it. Sent without link previews it stays so, which an edit can't be
>   told. Each thing sent after it says for itself who sees it: only after a
>   defer does the first take the defer's.
> - What they asked stands above the answer, in one line of up to 200
>   characters: Discord says above it only that they used the command.
> - `[image]` is `file`: a recording or a text file as well, as with a message.
> - In a DM nothing is for one alone: an answer that is goes when Discord is
>   started again.
> - An answer that isn't there after fourteen of the fifteen minutes comes as a
>   direct message, whoever was to see it, and the message in the channel says
>   so, without *Stop* from then on: it couldn't be taken away later.
> - A reminder goes to the channel of the turn that sets it, so one set on a
>   private one is posted in their direct messages, and so is one from a channel
>   where he may answer a command but not write.
> - If their direct messages are shut to him, both are lost. Discord says so only
>   once he writes there, so he and the README say what it takes.
> - With `THREADS_PER_CHANNEL` a private one is a conversation of its own. What
>   he remembers from it is kept with the rest, as from a direct message.
> - He has no relay tool there, as with `/voice`, nor does a slow answer ping.
> - Not tried on Discord.

**R30 ✔ A character picker for `/gw2 equip`** (S). Its autocomplete has to ask
ArenaNet inside Discord's three seconds and comes up empty on a cold cache
(`bot_commands.py:2050-2092`; the comment records you hitting it). Make the
character optional; with none, defer, fetch with no deadline and answer with a
select of up to 25 names. Keep autocomplete for typers.

> **Built 2026-12-23** (`bot_commands.py`). Where it differs from the text:
> - `/gw2 equip` with no name had since come to list every character's equipment
>   templates. It still does, and the menu is beneath that, and beneath the
>   answer to a name that matches none or several, shared or not.
> - The names are waited for at most five seconds once the answer is ready:
>   without them it goes with no menu.
> - Not tried on Discord.

**R31 ✔ "Show everyone" on private `/gw2` answers** (S). The `share` option must
be chosen before the answer is seen. Answer privately by default with a
ten-minute button only the caller may press that posts the shared rendering
publicly, mentions off and embeds suppressed. None on trading-post or goal
commands, none in a DM. Keep the option.

> **Built 2026-12-23** (`bot_commands.py`, `gw2_tools.py`). What is posted is
> the answer they saw, kept for the ten minutes and not asked for again, under a
> line with their name and the command. Of `equip` it is what the character
> wears, as with `share`. There is no button under why there is no answer (a
> refused key, a missing permission, a list still being made, ArenaNet not
> answering), nor under a list of their characters that `share` would keep from
> the channel. `/gw2 legendary` with no name, which answers for a goal, has one:
> setting the goal has none. Pressed after he
> was started anew, it fails. Not tried on Discord.

**R32 ✔ "Tell through Fritz" on a person** (S). A user context menu opens a form
whose submit runs the same `reserve_send` and delivery as `/tell message`, read
from the payload so a restart doesn't drop it. Every `/tell` rule holds
(member-only target, the guild check, key refusal, refusal timing).
*Decisions:* 26 (verbatim only) is untouched.

> **Built 2026-12-23** (`bot_commands.py`, `tell_person` and
> `tell_form_sent`; `/tell message` and the form go the same way from
> `_tell` on).
> - The form's id has whom it is for, and comes back from the sender's client,
>   which can put any there. So he asks Discord for the member again as it is
>   sent, which is `/tell`'s rule of members alone.
> - The refusal's time is counted from after that wait. Before it, the wait
>   would be hidden in a block's answer and not in that of closed DMs.
> - What anyone can see is said before the form opens: the relay is off, a bot,
>   Fritz himself, themselves, somebody who has left. A block is not, there or
>   anywhere.
> - What the form brings is listened for from the start, as the relay's own
>   form is, and not once his commands are there, seconds later.
> - The menu is there with the relay switched off, as `/tell` is, and says so.
> - Not tried on Discord.

### H. New things he could do

**R29 ✔ A native poll when asked** (M). A message can carry a poll (question up
to 300 characters, up to 10 answers of 55, up to 32 days, optional
multi-select); it can't be edited, needs Send Polls, and Fritz can read the
result of his own poll without any intent. An agent tool `create_poll(question,
answers, hours)`, server turns only, one open poll per channel, refused after a
turn that read the owner's mail, as the reminder tool is (`agent_tools.py:605`),
and after the web. Send Polls is not in the invite. A confirm press or an admin
limit is your call.

> **Built 2026-12-24** (`discord_polls.py`; `create_poll` and `channel_poll` in
> `agent_tools.py`).
> - *No press to confirm it, and no setting.* The limit is the server's own: his
>   role needs *Create Polls* (as Discord's settings call Send Polls), and so
>   does whoever asks, or he would be a way round it. The desktop app's
>   invitation asks for it now.
> - *A second tool sees to the one there is,* and is offered only where there is
>   one: how it stands, close it, take it away. Without it a poll with a mistake
>   in it would stay, and keep the next one out, for as long as it runs. The last
>   two are for whoever asked for it, those who may manage messages there and his
>   admins.
> - He keeps where a poll is and when it closes, in `fritz.db`, and not who asked
>   for it: it is a reply to their message, so Discord says. Once that message is
>   deleted, only the others can have it closed.
> - *After the web, but not after a quote:* a message somebody replies to counts
>   as the web for the rest of his tools, but "make a poll of this" is what a
>   reply is for, and most who write there can ask him for a poll themselves. To
>   take one away is another matter, as its votes go too: not where he has read
>   the message of somebody else that they reply to, nor after the web or the
>   owner's mail.
> - A poll he is sent, asked about or that is replied to, he reads, with its votes
>   where Discord gives them. He said of any that he couldn't.
> - A poll that a schedule puts up each week was not asked for here, and isn't
>   built.
> - Not tried on Discord, nor with the model.

**R34 ✔ A server event for group plans** (M). A bot with Create Events can make
a scheduled event members can mark and see in their own zone
(`resources/guild-scheduled-event.mdx`; 2.6.4's `Guild.create_scheduled_event`).
A server-only tool that proposes the event and creates it after the asker
presses Confirm. Personal reminders stay on the scheduler. Create Events is not
in the invite. Modest value for a few small servers.

> **Built 2026-12-24** (`discord_events.py`; `propose_event` in `agent_tools.py`;
> `discord_here.py` has what it shares with the polls).
> - *The proposal is a message with all there is to the event, and what is made is
>   what it shows,* marks and addresses as plain text, so that nothing is hidden
>   in it. Its button's id has whose it is, when and in which voice channel, so
>   nothing is kept of it, and it can be pressed once he is started anew.
> - Whoever asks needs *Create Events* there as well as his role, looked at when he
>   proposes and again at the press. The desktop app's invitation asks for it now.
> - *Call it off,* beneath the event, which this item doesn't have: an event of his
>   can otherwise be changed only by those who may manage everybody's. It asks
>   once more, as the marks people gave it don't come back. And *Start it*, for one
>   in a voice channel: Discord starts only the others at their time, and cancels
>   one that never began.
> - It may be asked for after the web or on a reply to somebody's message, as they
>   read it before they press. Not after the owner's mail, by the rule for all
>   that goes elsewhere.
> - Discord wants a place and an end of one that is in no voice channel: *Here on
>   Discord* and two hours, unless they say.
> - Where Discord makes one and its answer is lost, the library asks again and
>   there are two, of which one has no button. Whoever may manage events can take
>   it away; he deletes none that only looks like his.
> - Not built: events that repeat, a picture, stage channels (they want three more
>   permissions), telling what is on the calendar.
> - Not tried on Discord, nor with the model.

**R35 ✔ Conversation threads** (M; not being built, by answer 3). On "thread
this" or a button under a long answer, start a thread from the asker's message;
in a thread he opened for someone, treat that person's messages as addressed to
him with no mention, and give it its own conversation whatever
`THREADS_PER_CHANNEL` says. Mention-free reading needs Message Content, so it
excludes R12. Create Public Threads is not in the invite, and per-thread memory
must be covered by `/forget` and `/export`.

**R37 ? User install for a few commands: not now** (M). A user-installed command
follows its installer everywhere, receives only interactions where Fritz isn't
a member, is limited to five followups and is forced private where a server
turns off Use External Apps. Your GPU would then serve places you never see,
and the docs don't say whether a non-public bot can be user-installed by
others; the checker could not confirm it either way and advises against
planning it. Revisit after R5 and R24 only if you want it.

## Considered and not recommended

| Idea | Why not |
|---|---|
| Long answers as one Components V2 message (4,000 characters) | The V2 flag forbids plain content and can never be removed, streaming would need rewriting, and the chunker already handles long answers. Two of three lenses rejected it and the checker agreed; revisit when Collapsible ships. |
| Components V2 for `/help`, `/about`, `/health` or relay cards | Embeds do the job, legacy messages won't be deprecated, and relay DMs are recognised by their embed footer. |
| Collapsible, Overflow Menu, Color Picker, thumbnail sizes (17 Dec 2026) | In no discord.py release or on master (open PRs #10563, #10574, #10582); hand-built payloads would bypass the view store the relay depends on. Revisit when released; Collapsible is the interesting one. |
| Modal checkboxes, radio groups and file upload (2.7) | No form needs them; Decision 19 moved document upload to the admin panel; the relay never carries attachments. |
| User, role, channel and mentionable selects | Decision 25: in a DM a user picker offers only the two participants. |
| Live spoken conversation (voice receive) | No released receive path works under DAVE; an always-listening bot also cuts against the privacy stance. R36 is the stand-in. |
| Voice channel status, soundboard, stage channels | Intrusive or a novelty; extra permissions for no assistant use. |
| Reactions as controls or acknowledgements | A button needs no permission or intent and shows who may press; the stream needs a message to edit. |
| Webhooks to speak as other personas | Needs Manage Webhooks and falls outside the bot's own edit, reply and button handling. |
| Search Guild Messages (19 Mar 2026), channel history | Needs Message Content and reads everyone's history, against the roster-only-of-people-who-address-him stance. |
| Re-answering an edited message | The earlier turn is checkpointed; Stop (R7) plus asking again covers it. |
| Pins by Fritz | Needs the separate Pin Messages permission since early 2026, for little value. |
| Per-server avatar, banner, bio | Cosmetic, and needs 2.7. Set the global profile in the portal. |
| Command localisation, per-guild sync, `default_member_permissions` | English persona, global sync needed for DMs, and admin here means `ROOT_USER`, not a server permission. |
| Webhook events (HTTP), linked roles, monetisation, Activities, Rich Presence, Social SDK | Each needs a public endpoint, a verified team app or a game; nothing for a private assistant. |
| Content-scanning attachment flags (28 Oct 2026) | For apps that repost user media; Fritz doesn't. |
| Sharding, the 100-server review | Review is now at 10,000 users (10 Jun 2026); sharding at 2,500 servers. |
| Permission-lookup endpoints (30 Oct 2026) | discord.py computes permissions locally for the one check he makes. |
| A `/feedback` form | Friends can tell you directly. |

## Found along the way

Not in the 37, but worth knowing:

- **One-shot reminders live only in memory** (`scheduler.py:488-507`): they
  don't appear in `/schedule list` and are lost on a restart even when not yet
  due.
- **A reminder whose DM can't be reached fails forever** (403, error 50007 or
  50278 when no server is shared). After a few in a row the schedule could
  pause and its owner be told on the desk.
- **A placeholder orphaned by a restart** stays on "Mister Fritz is
  thinking..." for good; nothing records its id to tidy it.
- **The upload limit is 20 MiB by default since 3 September 2026** (it was
  10 MiB from January 2025). The comment at `bot_commands.py:1045` still says
  25 MB; `/export`'s 8 MiB cap is fine. Limits now vary per person and per
  server (higher with Nitro or boosts), and nothing checks a `/gen` image or a
  `/voice` file against `Interaction.filesize_limit` or `guild.filesize_limit`
  before sending, so an oversized upload just fails inside a generic except.
- **Hidden channels arrive obfuscated** since 16 November 2026 (named
  `___hidden___`, with a flag). No discord.py release knows the flag; the
  installed `channel.py` reads `bitrate` and `user_limit` as plain keys for
  voice channels, and the docs don't say those survive. He evidently still
  runs, and a search of discord.py's tracker finds no parse-crash report a
  month after the rollout, so this is low urgency: one look in a test server
  with a hidden voice channel, during the voice live check. The same smoke
  test should cover a channel's `application_id`, which became nullable on
  5 August 2026 (tagged a breaking change); Fritz doesn't read it, and whether
  2.6.4 parses it strictly wasn't checked.
- **Age assurance** (change log, 22 September 2026). Discord says apps keep
  working; the one bot-facing note is that private profiles hide custom
  statuses. Worth watching whether first-contact relay DMs and DM reminders
  to younger friends start landing in Message Requests (the help-centre
  article could not be read). The relay already treats a 403 as final.
- **`setup_steps.py:267-268`** describes the limited intent flag as for bots in
  under 100 servers; the review threshold is now 10,000 users.
- **Upstream issue #10539** (open): when the intent is off, the "disallowed
  intents" close is sometimes lost and the client reconnects several times
  before raising, so the desktop's "switch the intent on" message can be slow
  to appear. R12 makes it moot.
- **Three private library names** are used (`_has_any_error_handlers`,
  `_view_store._dynamic_items`, `__discord_ui_compiled_template__`), each
  commented; each needs a look on any upgrade.
- **The bot-join system message names who added him** since 30 November 2026
  (the `actor` field); 2.6.4 doesn't parse it, so it's only in the raw payload.
  R6 could use it.
- **No API version change** in 2025-2026: v10 is current and discord.py uses
  it. No retirement touches the calls Fritz makes, other than voice.

## Questions only you can answer

Each has a default I'd take if you'd rather not decide now. All thirteen were
answered on 2026-12-22: see
[your answers](#the-owners-answers-22-december-2026).

1. **Voice channels:** keep them (R1's upgrade with davey 0.1.7, under Decision
   9) or retire `/join` and `/leave`? *Default: a two-minute live `/join` to
   confirm the diagnosis, then keep them, since the README advertises it and
   the upgrade is small; retire if you'd rather not carry davey.*
2. **The portal:** is *Public Bot* ticked, and is *User Install* ticked on the
   Installation page? *Default: untick both, unless friends add him to their own
   servers themselves; then keep Public Bot on and rely on R6's join notice.*
3. **Message Content intent:** drop it if the live check passes (R12), giving
   up mention-free threads and others' replied-to text in servers? *Default:
   drop it.*
4. **Should `@everyone` or `@here` ever summon him,** and should a mention of
   his own role? *Default: everyone no, own role yes.*
5. **Reminder pings:** should a reminder in a server mention its owner, and
   should recurring schedules ping? *Default: one-off reminders ping their
   owner; recurring ones don't, with a per-schedule switch.*
6. **Other people's words in a turn** (forwards, replied-to messages, the
   context menu): allowed as quoted material, and with which tools?
   *Default: allowed, labelled as quoted, relay and workspace tools unbound,
   not kept in memory.*
7. **Who may press Stop:** the asker only, or admins too? *Default: the asker
   and admins.*
8. **The invite:** add only what a chosen feature needs (Connect and Speak if
   voice stays; Send Polls, Create Public Threads, Create Events, Send Voice
   Messages only with R29, R35, R34, R27)? *Default: yes, decided together,
   one constant.*
9. **A status visible in every server:** acceptable, and in what words?
   *Default: yes, generic butler lines that never name a person or task.*
10. **A long turn's answer as a fresh reply that pings the asker** (R18),
    or always an edit in place? *Default: fresh reply after 30 seconds.*
11. **A generated `/help` listing `/tell` and `/relay`** (plan 13 dropped
    "relay docs including /help" as framed)? *Default: yes.*
12. **Voice notes answered with a voice message** (now R38)? *Default: not
    yet; ship the Opus upload first.*
13. **`/gen` and adult content:** the portal gained age-restricted labels on
    10 December 2026. *Default: no change, unless `/gen` can produce adult
    images.*

## A suggested order

_Redrawn 2026-12-22 from your answers. Voice moved to the front, because it is
broken now and everything after it is then built and tested on 2.7.1 once._
Small slices, each its own commit or two, in the order I'd ship them:

1. **D0 The portal, and one look** (about 15 minutes, yours; no code): untick
   *User Install* and *Public Bot* (answer 2 says how), and see what your phone
   shows when a reminder arrives (R4, R18). A `/join` before the upgrade is no
   longer needed.
2. **D1 Voice channels work again:** R1. Its live check: a sound heard in a
   channel, a relay button sent before the upgrade still answering after it, and
   a voice channel hidden from his role (the obfuscation note).
3. **D2 Nobody pinged or summoned by accident:** R2, R3, R5, R6, R8, R13, R17, R39.
4. **D3 Reminders that reach people:** R4, R10, R20.
5. **D4 He speaks on Discord:** R40, then R27, R38 and R26.
6. **D5 While he thinks, and what he reads:** R7, R9, R11, R16, R14.
7. **D6 The intent:** R12 after its live check (R28 only if it fails).
8. **D7 Commands and forms:** R19, R21, R22, R18, R30, R31, and R15.
9. **D8 New abilities, as you choose:** R24 then R23, R25, R32, R33, R29, R34,
   R36.

Not being built: R35 (answer 3) and R37.

## Key sources

- Discord's developer documentation, from its public source repository, read
  2026-12-21: https://github.com/discord/discord-api-docs/tree/main/developers
  - Change log: `developers/change-log.mdx` (entries of 2 Sep 2025, 25 Aug 2025,
    3 Mar 2026, 10 Jun 2026, 11 Sep 2026, 3 Sep 2026, 16 Nov 2026, 30 Nov 2026,
    17 Dec 2026 most relied on)
  - Voice and DAVE: `topics/voice-connections.mdx`,
    `topics/opcodes-and-status-codes.mdx` (voice close code 4017)
  - Messages: `resources/message.mdx` (allowed mentions, flags, forwards,
    snapshots, voice messages, polls), `resources/poll.mdx`,
    `resources/channel.mdx` (typing, threads, obfuscated channels)
  - Intents: `events/gateway.mdx`,
    `gateway/you-might-not-need-a-privileged-intent.mdx`
  - Commands and components: `interactions/application-commands.mdx`,
    `interactions/receiving-and-responding.mdx`, `components/reference.mdx`
  - Installation and public bots: `resources/application.mdx`,
    `topics/oauth2.mdx`
  - Formatting: `reference.mdx` (timestamps, command mentions, upload limits)
- DAVE protocol: https://daveprotocol.com/
- discord.py release notes: https://github.com/Rapptz/discord.py/blob/master/docs/whats_new.rst
- discord.py issues and pull requests: #10419 (4017 before 2.7), #10549 and
  #10557 (silent audio with davey 0.2), #10548 (the fix, open), #10560 (view
  store and `DynamicItem`), #10520 (first-connect crash), #10539 (intent-off
  reconnect race), #10230 (sending voice messages), #10473 (obfuscated
  channels): https://github.com/Rapptz/discord.py/issues
- PyPI: https://pypi.org/project/discord.py/, https://pypi.org/project/davey/
- Read again on 2026-12-22 for the answers: the change log's 10 December 2026
  entry (age-restricted labels); `topics/permissions.mdx`; diffusers'
  `pipeline_stable_diffusion_xl.py`, for a safety checker (none).

## The owner's answers (22 December 2026)

Twelve of the thirteen took the default. The first needed a choice, and the
twelfth added an item.

1. **Voice channels.** **Answer: keep them, and upgrade.** R1 goes first. This is
   also your say under Decision 9 for `davey`, held at 0.1.7. The live `/join`
   the default asked for first is dropped: the upgrade's own check covers it.
2. **The portal.** **Answer: the default,** both unticked. Yours to do, on the
   bot's page in the Developer Portal: *Installation* › untick *User Install*;
   *Bot* › untick *Public Bot*. If it won't let you, set *Installation* ›
   *Install Link* to *None* first (from memory, not from Discord's docs). From
   then on only you can add him to a server, and the invitation in Settings
   works for you alone.
3. **Message Content intent.** **Answer: the default,** dropped if the live check
   passes. So nothing here may count on reading messages that aren't addressed
   to him: R35 is out, R25 is narrower, and R28 is only the fallback. Leave the
   intent on in the portal until R12 ships. *It passed on 2026-12-23.*
4. **Who summons him.** **Answer: the default.** `@everyone` and `@here` never do;
   his own role does. With answer 3, a role mention may arrive without its text,
   so R12's check now looks. *It does: he asks to be named.*
5. **Reminder pings.** **Answer: the default.** A one-off reminder pings its
   owner; a recurring one doesn't, unless its own switch is on.
6. **Other people's words.** **Answer: the default:** quoted, labelled, without the
   relay and workspace tools, and not remembered. One rule for R11, R23 and R25:
   - The quote goes in the turn's context, which is never kept
     (`mister_fritz.py:192-214`), rather than in the person's own words, so the
     transcript never holds it. His answer is still kept there, and may repeat
     some of it. A new turn flag stops the memory extraction, as Guild Wars 2's
     does (`mister_fritz.py:2196-2198`).
   - No relay tool, and no workspace, which is what gives a turn its file tools
     (`mister_fritz.py:1387`).
   - The turn starts marked as one that has read the web
     (`_TurnFlags.read_the_web`), so your mail, files and calendar are refused
     for the rest of it. That goes one step past the default: a forwarded
     message can be written to steer him just as a web page can.
   - The cost: a follow-up question a turn later no longer has the quote.
7. **Stop.** **Answer: the default,** the asker and admins.
8. **The invite.** **Answer: the default,** one constant, and only what a chosen
   feature needs: Connect and Speak with R1 (274881170432), then Send Voice
   Messages with R27's second step (70643625348096). Polls and events add theirs
   if they are built.
9. **A visible status.** **Answer: the default,** generic lines that never name a
   person or a task.
10. **A long turn's answer.** **Answer: the default,** a fresh reply that pings the
    asker once a turn has run past 30 seconds.
11. **A generated `/help`.** **Answer: the default,** `/tell` and `/relay` in it.
12. **Voice notes answered aloud.** **Answer: the default** (the Opus upload
    first), **and in the plan.** It is R38.
13. **`/gen` and adult images.** **Answer: the default,** no change unless `/gen`
    can make them. Reading the code, nothing stops it: see R39, which keeps the
    portal as it is.

## Items the answers added

**R38 A voice note gets a voice message back** (M, after R40 and R27). A voice
note already becomes the prompt when it comes with no typed words
(`main_discord.py:619-645`), and is answered in text alone. For those turns, ask
for the short spoken style `/voice` uses (30 words or fewer,
`mister_fritz.py:172-173`), stream the text as now, and follow it with the same
words as a voice message through R27's helper. The text always comes first and
stays: a voice message can't carry words or be edited, and if the speech fails
nothing is lost.
- DMs first. In a server, only where he has Send Voice Messages.
- Never for a typed message, a clip sent with typed words, or a forwarded voice
  note (R11), which is somebody else's. This matches the desk, which speaks only
  the turns that were spoken to it.
- It waits its turn with `/voice` for the speech engine, and one setting turns it
  off.
- Its audio is deleted once sent. `/voice` keeps its files in `output/` for reuse
  (`tts.py:101-108`), which is wrong for a private reply.
- *Not known:* how long the speech adds. Measure before it ships.

> **Built 2026-12-23** (`main_discord.py`). Where it differs from the text:
> - *What the speech adds:* half as long as it lasts, on this PC with Kokoro. An
>   answer of thirty words is 11 seconds, and comes 5½ after the writing; one of
>   three words, 1 to 2. He is seen typing meanwhile.
> - *Nothing is kept.* The clip he was sent is deleted before the answer is made
>   into speech. The sound of that is only in memory; XTTS writes a file for each
>   sentence, which goes once it is read.
> - *A legendary plan is still beneath the written answer,* and isn't read out.
>   So a voice note is a source of its own (`DISCORD_VOICE_NOTE`), and `/voice`
>   keeps its own.
> - *A clip with a picture* is answered in writing, as one with typed words is.
> - Where he has no voice, no Opus, or may not send one, it is as it was: in
>   writing, at its usual length. `DISCORD_VOICE_REPLIES=false` makes it so everywhere.
> - A forwarded voice note is heard (R11), and never answered aloud.
> - Not tried on Discord.

**R39 `/gen` stays fit for everyone** (S). Discord has asked since 10 December
2026 that an app which can share adult content be labelled for it. The label is
for the whole app: he would then answer adults only, and run commands only in
age-restricted channels. `/gen` loads Stable Diffusion XL's base model
(`image_generator.py:38-43`), whose pipeline has no safety checker, with an
empty negative prompt (`image_generator.py:184`), and nothing reads the prompt
first. So put the guard where `/gen` and the agent's image tool both pass, in
`generate_image`: refuse a plainly adult prompt, in his voice, and always add a
fixed negative prompt. That makes the case for no label an honest one. It lowers
the odds and isn't a guarantee. *Not tried:* no image was made; this is from the
code. It matters only where the `[image]` extra is installed, which your venv
and the installed app don't have.

**R40 Give him a voice on Discord** (M, before R27, R38 and R26). Every spoken
item needs a speech engine, and the only one the brain knows is Coqui XTTS in the
`[voice]` extra: about 2 GB of weights and 4 GB of graphics memory beside his
language model (`README.md:97`). It isn't in your venv or the installed app. Two
ways:
- **The desk's own voice, Kokoro (my pick).** George, on the CPU, from files the
  desk app already fetches (`desktop/src-tauri/src/kokoro_tts.rs`,
  `desktop/scripts/fetch_voice.py`). He would sound the same in both places, take
  nothing from the graphics card, and `/voice` would work in the installed app
  too. The brain pack already carries `onnxruntime` and `numpy`. The work is a
  Python twin of the shell's phonemes, tokens and voice pack, held to the shell's
  output by a test, behind the `generate_speech` that `/voice` calls. *To check
  first:* that the model runs on the brain's onnxruntime 1.23.2 (the desk uses
  1.26), and that espeak-ng stays a separate program, fetched and not shipped, as
  the desk has it.
- **XTTS, by installing `[voice]`.** No code, but torch, the weights and the
  graphics memory, and never in the installed app.

> **Built 2026-12-23** (`kokoro_voice.py`, `speech.py`). Both checks passed: the
> model runs on onnxruntime 1.23.2, and espeak-ng is run where the desk's fetch
> put it, never shipped. The desk and the brain make the same phonemes, the same
> tokens and as many samples of the same four sentences, one of them with a
> pound sign, a time and a Polish name. `desktop/src-tauri/voice-cases.json` holds the two together:
> the tests of each read it, and the four sentences are compared by hand, with
> the fetched voice. Where it differs from the text:
> - *He says samples, not a file.* `generate_speech` gave the path of a WAV kept
>   in `output/`; now a voice has `say`, which gives the sound itself, and
>   nothing is kept. XTTS sits behind the same `say`, and its file goes once it
>   is read.
> - *FFmpeg isn't needed.* The library encodes Opus itself and only wants 48,000
>   samples a second in two channels; the one between each two of his 24,000 is
>   worked out here. So `/health` no longer asks for FFmpeg, and R27 can do
>   without it too.
> - *A voice fetched while he runs is his at once*, in XTTS's place too.
> - *XTTS still speaks where Kokoro isn't fetched* and the extra is installed,
>   asked for or not, as it does today.
> - *Its memory is given back after each line.* By default it is kept, and grew to
>   575 MB after fifteen seconds of speech; this way it stays near 210, at the
>   same speed. He takes about half as long over a line as the line lasts.
> - Not tried: `/voice` on Discord itself, XTTS (it isn't installed here), and
>   any of it on Linux.

### Two new questions, with defaults

14. **His voice on Discord** (R40): Kokoro, or XTTS? *Default: Kokoro, with XTTS
    still used where `[voice]` is installed and asked for.*
15. **`/gen`** (R39): the guard, or the age-restricted label? *Default: the guard,
    and no label.*

## Decisions to record (proposed for `DECISIONS.md`, continuing from 68)

- **69.** Voice channels stay. discord.py is 2.7.1 or later, and `davey` is held
  below 0.2 until a discord.py release supports it.
- **70.** Nothing he writes on Discord pings anyone unless that send names who.
  Three do: a one-off reminder and a slow answer, to the person who asked, and a
  recurring schedule whose own switch is on.
- **71.** On Discord he is summoned by a DM or his name, never by `@everyone` or
  `@here`; to his role, whose message Discord sends him empty, he answers that
  he must be named. He asks for no privileged intent, so no feature may count on
  messages that aren't addressed to him.
- **72.** Someone else's words in a turn are quoted and labelled. That turn has no
  relay, file or Google tools, and no memory is made from it.
- **73.** He is his owner's to add: not a public bot, no user install, and every
  command is pinned to servers he was invited to and his own DMs.
