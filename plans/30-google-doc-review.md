# 30. Fritz reads your Google Doc, and marks it up

[← back to index](README.md) · [plan 14 — the desktop companion](14-desktop-companion.md) (PR 15, his Google) · [plan 25 — Google in the installer](25-google-in-the-installer.md) · [decisions](DECISIONS.md)

_Written 1 January 2027, from the tree at `d455152`. The owner asked whether Fritz could review a Google Doc and give critique on it, and ideally put his suggestions on the doc itself. He can. The slices are R0–R4 (R for review). Plan 14's build conventions hold: tests and mutants in scratch, one commit at a time, the owner's review before each push. The first half of R0, the trial of his judgement, was run the same day, and **R1, critique in chat, was built that day too**. The second half, suggestions on a real doc, was [tried that evening](#googles-half-suggestions-on-a-real-doc), and **R2 and R3, the sign-in and the suggestions, built after it**. Before any of that was pushed the owner had him write with [a Google account of his own](#his-own-account-and-when-he-may), and the last check found that what he took for a request was too wide: both were built anew. No real doc of the owner's has had any of his yet. Line numbers drift: find the symbol._

---

## The short version

- **Suggestions on the doc itself are possible, and only lately.** Google opened them to programs on 30 September 2026, for personal accounts and Workspace alike: real suggested edits that you accept or reject, and comments pinned to the words they are about. Before that a program could only change the text outright.
- **Critique in chat needs no new permission.** The sign-in Fritz has already lets him read a doc whole, with the place of every word. He only needs the Google Docs API switched on in your Google Cloud project, which is one button.
- **Writing needs one new permission, and Google has none that means "suggest only".** The one that lets him suggest also lets a program edit. So the promise that he only suggests is kept by his own code, which has no way to write anything else, and is checked after every write.
- **What the doc says can't make him write.** He writes only where your own message plainly asks for it, or says yes to a question that his code put to you. His code decides that, not the model.
- **His critique is good enough to build, as a proofreader who also checks the facts.** In the trial on 1 January 2027 he found 34 of 47 planted faults, twice over, and about one in ten of his rewordings made the text worse. Judging an argument is beyond him. [What the trial found](#what-the-trial-found) has the rest.

## What you'd see

> **You:** Review this and put your suggestions on it: docs.google.com/document/d/…
>
> **Fritz:** *(📝 Reading part 2 of 5)* … I have read it through. The argument is sound, but it arrives on the third page. I have left eleven suggestions and four remarks on the doc, each with my reason.
>
> *Beneath his reply, the whole list: a number, the words, what he'd change, and why.*

- **"Review this"** alone gives the critique in chat and touches nothing. "Put 1, 3 and 7 on it" then does just that.
- **On the doc,** a change of wording is a suggestion, with his reason as a reply beneath it. A remark with no rewording is a comment on those words. What he thinks of the whole stays in the chat.
- **They stand under his own name,** as he writes them with a Google account of his own that you share the doc with.
- **"Take your suggestions back"** removes those he made and you haven't yet accepted.

## What there is now (read from `d455152`)

- **Google is read-only.** `google_mcp.py` runs workspace-mcp 2.8.0 with `--read-only --tools gmail drive calendar`, on the owner's turns alone. README, Settings › Google and `setup.py --google` all say that he changes nothing there.
- **He can open a doc today, but not review one.** `get_drive_file_content` gives its text, cut to the first 8,000 characters (`RESULT_MAX_CHARS`), about three pages, and he is refused the rest (`READ_ON`).
- **What he reads is fenced** (`turn_flags`): after reading yours he sends nothing out of this machine, and after the web or somebody else's message he doesn't read yours.
- **A long answer can already be shown whole.** `gw2_legendary` puts its plan beneath his reply as it is (`turn_flags.gw2_beneath`, `BENEATH_SURFACES`), since Gemma shortens what it is told to repeat. A critique wants the same.
- **Room:** 32,768 tokens in all (`MODEL_CONTEXT`), of which his character and tools take up to about 11,000. A call of its own inside a tool starts with the room empty.

## What Google allows (read 1 January 2027)

| | |
|---|---|
| Suggested edits | `documents.batchUpdate` with `writeControl.writeMode: SUGGEST`: every update in the request becomes a suggestion. Out of preview since 30 September 2026. |
| Comments on words | `InsertCommentRequest`, with a range and up to 2,048 UTF-8 units of text. Same date. |
| A reason under a suggestion | `AddCommentReplyRequest` takes a `suggestionId`, and the answer to a batch names the suggestions it made. |
| Taking one back | `DeleteSuggestionRequest`, for the suggestion's own author. |
| Reading | `documents.get` takes `drive.readonly`, **which his sign-in has**. |
| Writing | `documents`, `drive` or `drive.file`. None of the three is for suggesting alone. |
| A guard against a doc that moved on | `requiredRevisionId`: if the doc has changed since, nothing is done. Given only to somebody who may edit the doc. |
| Limits | 60 writes and 300 reads a minute for each person. |

**One warning of Google's shapes the design.** A batch can half fail: the change of text may be saved while the suggestion it belonged to is not. The answer's `commentUpdateState` says so. That would leave a plain edit in your doc, so he checks for it every time ([below](#after-every-write-he-looks)).

**Not said by Google, so R0 tried it:** who a suggestion is shown as coming from, and whether comments, replies and taking back work in a request marked `SUGGEST`. [What came of it.](#googles-half-suggestions-on-a-real-doc) Still not known, as it takes a second person: whether the doc's other readers are e-mailed, and whether an `@` or an address written in a comment notifies that person as it does in the editor (Google says only that comments behave alike there).

## Design

### Not through workspace-mcp

It can suggest, but it is the wrong tool for this. I ran the installed copy here, with a made-up client and nothing sent to Google, and read what each way of starting it offers and asks for:

| Started with | Tools that write | The sign-in asks for, beyond today's |
|---|---|---|
| `--read-only`, as today | none offered to him | nothing |
| `--read-only`, with `docs` | the same | `documents.readonly` |
| `--permissions … docs:full` | 20 more, among them sharing files and changing who may see them | `documents` **and** `drive.file` |

Its comments want more still: the `drive` permission, to see, edit and delete everything in your Drive. And its *find and replace* changes every place the words occur, with no check that the doc is the one he read.

So a small module of his own, `google_docs.py`, talks to Google's Docs address directly: one read and one kind of write. workspace-mcp stays read-only and is never given the key that writes.

### Reading: the whole doc, in place

- **`documents.get`**, every tab, with pending suggestions inline, which Google says is the only view whose positions may be written back to.
- **With the sign-in there is.** He reads workspace-mcp's token file, as Forget does, asks Google for an hour's access with it, and keeps that in memory alone.
- **Laid out as numbered paragraphs,** each knowing where it begins. Headings, lists and table cells are marked as what they are. Pictures and chips are named, not read.
- **Your address is taken out** of what the model sees, as everywhere else. A paragraph that holds it can be critiqued, but not suggested on where it stands.
- **Up to some 28 pages of prose,** counted in tokens (`tokens.about`) and not in characters: a page of figures takes three times the room of a page of prose, and Ollama drops what doesn't fit without a word. Past that he says so and asks which heading or tab you want read.
- **Said plainly:** the Docs API not switched on (with the page that does it), a Word file or PDF, a doc he can't open.

### Critique: three kinds of pass, and the quotes checked

1. **The whole,** once: what it is for, what works, what doesn't, at most five points about its argument, order and tone.
2. **The facts,** once (added after the trial): he lists the names, numbers, dates and places the doc states, works out each sum and share, and only then says what contradicts what, what is claimed with nothing behind it, and what is said twice. This is thinking with an end to it: his own thinking took over a minute a doc and often never finished.
3. **Each part,** about 6,000 characters at a time at paragraph ends. The model answers in a fixed form (a JSON schema): which paragraph, the exact words, what to put instead or nothing, and why.

His thinking stays off in all three. The first and second are told to leave grammar alone, or they spend their answers on it. Every text in the form has a longest length, and a pass that comes back cut off or not at all is asked once more at the model's usual temperature, then done without, and he says so.

All the calls go through LangChain with the turn's own settings, so that *Stop* reaches them, and are tagged `nostream`: without that, the executor would write their JSON into his reply as it comes. (Memory extraction's way, Ollama's own client, can't be stopped.)

Then plain code looks over every item, since a model will quote words that aren't there:

- The words must stand in that paragraph exactly once. Curly quotes, dashes and odd spaces are evened out first.
- A change is cut down to the words that differ, so that you see "utilise → use" and not a struck-out paragraph.
- **The word `null` is nothing:** he writes it out as a word, as the fault or as what to put instead. Unchecked, it would have been suggested on your doc.
- **A remark must be a fault.** Each says in a field of its own whether something is wrong, and those that say no are dropped. He likes to list what he checked and found in order.
- **A reworded sentence is read again whole,** by him, before it is offered, and by code for a doubled full stop. The bad ones in the trial were good words in a sentence they no longer fitted.
- Dropped: a remark on a heading that gives nothing to put instead, a change that changes nothing, one that overlaps another or a suggestion already pending there, and one that would remove a picture, a chip or a footnote's mark.
- **Names and addresses are defused:** an `@`, a `+` before an address, and e-mail addresses are taken out of every comment and reason, so that nothing in a doc can have him notify somebody. So are `*` and `_`, which Google turns into bold and italics there.
- **Changes that touch each other are made one,** with both reasons: Google joins them into one suggestion.
- At most 25, the weightiest first. He says how many more there are, and where they begin.

`focus` is your own words for what to look at ("only the tone", "is the ending too long?").

**What it costs.** At the 120 tokens a second Gemma was measured at, I'd expect under a minute for five pages and two to three for twenty. In the trial, docs of up to 1,060 words took 17 to 24 seconds. He shows which part he is reading, and *Stop* works until the first write. From there he finishes the write and its check, and says what he did. Somebody else who asks him something meanwhile waits until the part he is on is done. His first answer after a review starts a few seconds late, as he has to read his own instructions again.

### Two tools, and who decides to write

- **`review_google_doc(document, focus, on_the_doc)`** reads, critiques, and keeps the result in memory (the latest for each doc, for a day or until he restarts).
- **`mark_up_google_doc(document, numbers)`** puts kept items on the doc they came from.
- **When he may write** is looked at once, as the tool is called, before it reads anything:
  - `on_the_doc` counts only if the doc's link is in the message you just sent. Otherwise he gives the critique and asks. So a doc he has to look up by its name takes two messages.
  - `mark_up_google_doc` takes only numbers from a list you were shown in an earlier turn of that conversation.
  - Neither writes on a turn that has already read anything of yours, the web, or somebody else's message. The tool's own reading comes after this look, and doesn't count.
- **One doc a turn. Never from a reminder.** Owner only, as his other Google tools are, and not on the web chat unless `GOOGLE_WEB_ENABLED`.
- **What is left to the model** is whether "review this: ⟨link⟩" asks for suggestions too. If it guesses wrong, you have suggestions you didn't ask for, on a doc you named, and "take them back" removes them.
- **Where the list is shown:**
  - Beneath his reply on Discord, Telegram and the web chat, by the way `gw2_legendary` has now, made to serve both.
  - In private alone. In a server's channel everybody would read your doc's words, so there he says how many items there are and that he'll show them in a direct message. (Guild Wars 2's answers keep to private as well. His other Google tools leave it to you.)
  - At the desk, whose bubble is small, he says the three weightiest. `/voice` counts as a channel: others may be listening.
  - A reply cut short loses what is beneath it. What he had already written on the doc is noted (`fritz_utils.did`), so he says so even then.

What a hostile doc could then do is win itself bad suggestions, on itself, which you reject.

### The key that writes

A second sign-in, of its own, off until you turn it on (`GOOGLE_DOCS_SUGGEST`). It asks Google for one permission and keeps its token in a file of its own, in a folder workspace-mcp doesn't look into (any `.json` beside its tokens it takes for a user's). It uses the client you already made. With A below it also asks for your address (`openid email`), so that signing in to the wrong account is caught, as the other sign-in catches it.

**Which permission is the one real choice here:**

| | **A. Every doc** (`documents`) | **B. Doc by doc** (`drive.file`, Google's own file picker) |
|---|---|---|
| Google's words | "See, edit, create, and delete all your Google Docs documents" | "…only the specific Google Drive files you use with this app" |
| You do | sign in once | sign in, then hand him each doc: Google's picker opens on this PC and you choose it |
| From your phone, on Discord | works | only for docs already handed over |
| If his code were wrong, or the key stolen | any doc of yours could be changed (Google keeps the earlier versions) | only those you handed him |

**My pick is A,** because you can send him a link from anywhere, and the guard below holds either way. B is the stricter one, and the same code serves both: Google allows `drive.file` by this route only when nothing else is asked for, which a sign-in of its own respects.

_Since then:_ A, and with [an account of his own](#his-own-account-and-when-he-may). So "every doc" is every one that is shared with him, which is most of what B was for.

### After every write, he looks

- **There is one way to build a write, and it always says `SUGGEST`.** No argument, setting or other path leaves it out, and a test reads the module to hold that. Should R0 find that comments can't be sent so, they get a builder of their own that can hold no change of text.
- **It may hold five kinds of request and no other:** insert text, delete a range, comment, reply, and delete a suggestion or comment of his own.
- **The order:** read the doc again and find each item's words anew (any that changed since are left out, and he says so); then, in one request, the remarks you asked for and the suggestions, from the last to the first so that none moves another; then, in a second, the reasons, as a suggestion has no id until it is made.
- **Each write names the revision it follows:** the first, the one he read; each after that, the one Google's answer to the last gave. If somebody has typed in between, Google refuses it. He then reads afresh and goes on with what isn't there yet, once.
- **No revision, no write.** Google gives it only to somebody who may edit the doc. On one you can only read or comment on, he gives the critique and says why it stays in the chat.
- **Then the check.** He reads the doc as it would be with every suggestion refused, before and after. **The two must be the same text.** That is only asked where the doc is still at the revision his last write left: if somebody typed since, he says he couldn't check. If the texts differ, or Google says the suggestions weren't saved, he stops, says what stands changed and where, and links the doc's version history. He doesn't try to mend it himself: that would be an edit.
- **What he put there is kept** by its ids, never its words, so that he can take it back.

## What the trial found

_R0's first half, run on 1 January 2027 with Gemma 4 12B as Fritz runs it. No Google Doc was touched._

An essay, a council proposal and a short story, 500 to 1,060 words each, with 35 faults planted and written down before he saw them: spelling and grammar, wording, meaning (sums, contradictions, claims with nothing behind them, promises not kept) and the shape of the whole. After the first runs I added the facts pass. Those three docs could no longer judge it fairly, so I wrote a fourth, a note about moving a repair cafe, with 12 more faults, before the pass had run on anything.

| | Found, of 47 (two runs) | Grammar, of 17 | Wording, of 9 | Meaning, of 17 | The whole, of 4 | Time a doc |
|---|---|---|---|---|---|---|
| As first designed | 27, 25 | 14, 14 | 7, 7 | 4, 2 | 2, 2 | 4 to 9 s |
| **With the facts pass** | **34, 34** | 14, 13 | 6, 7 | **11, 11** | 3, 3 | 17 to 24 s |

On the fourth doc alone, the fair test: 7 and 6 of 12 as first designed, 10 and 10 with the facts pass.

- **Thinking on isn't worth it.** One run on the first three docs took 74, 92 and 109 seconds, and three of its six answers ran out of room and came back empty. The essay went well; the story got nothing at all.
- **His rewordings:** 38 over the two runs, of which 4 left the sentence worse ("There are a several ways we could raise the money"). He changed almost nothing that was sound, and left the story's fragments and dialect alone.
- **His remarks on facts and the whole:** 62, of which 15 were wrong or no fault at all, 7 of them in one run on the essay. That is about one in four, the edge of what I'd allow, and why a remark has to say whether it is a fault.
- **What he catches,** in most runs: a total £500 out, 65% called almost three quarters (once of two), a yearly rent with two digits swapped, January against March, sixty lamps against forty, a paragraph said twice, a school-essay ending.
- **What he misses:** a promise the doc doesn't keep, a comparison that can't work, a request that comes too late, a library open on Saturday in one place and shut in another. In the story he missed clichés and a narrator who explains too much. **He is no judge of whether an argument holds, or of style in fiction.**
- **Parts of 2,200 characters** rather than 6,000 found one or two faults more in the first three docs, and brought thirteen changes and remarks on sentences that were sound. Left at 6,000.

**What this doesn't show:** the faults were mine and plainer than real ones, and I judged his answers alone. The longest doc was about three pages, so a doc of several parts hasn't been tried. Nor have two of the checks it led to: a remark that says whether it is a fault, and a reworded sentence read again. R1 runs the four docs once more with both.

**So:** the plan goes on. R1 is built as proofreading and fact-checking, and he doesn't claim to judge the argument.

### The same docs through R1 as built

_Run the same day, through `google_docs.py` itself, twice each. The four docs were no fair test any more, as I had tuned on all of them by then._

| | Found, of 47 (two runs) | Remarks off the mark | Rewordings that made it worse | Time a doc |
|---|---|---|---|---|
| The trial, with the facts pass | 34, 34 | 15 of 62 | 4 of 38 | 17 to 24 s |
| **R1** | **34, 31** | **14 of 39** | **0 of 31** | 17 to 35 s |

- **Reading each reworded sentence again worked.** None that was left made a sentence worse, though one or two were needless.
- **Asking whether a remark is a fault didn't.** There are fewer of them, but about one in three is still off the mark: 5 of 9 on the story, 9 of 30 on the other three. That is past the one in four I had called the edge. I kept the remarks, as they are where the wrong sums and dates are found, and nothing of this is written on a doc. **R3 shouldn't put remarks on a doc unasked.**
- **The same question, asked of each change to the wording, made him worse:** in two of nine tries he listed next to nothing. It is not asked there.
- **All four as one doc of four tabs,** about five pages and three parts: 37 seconds, 25 points, and one that there was no room for.
- **Whole turns, with a pretend Google on this PC.** Given a link he used the tool every time, and told of it in a few sentences. Given only what a doc is about, he asked for its link and didn't look in Drive.
- **What he did badly at first:** asked afterwards what he meant by number 3, for the list again, or in a channel for the first three, he made them up. His reply is kept in the conversation and the list isn't. And given the same link a second time, he answered from what he had said before. Now a turn that may be about a review tells him what he no longer has and which tool gives it. In the two rounds of turns since, he made up no point, and read the doc again when given its link again. Once he took "the last point" for the one they had last spoken of. He is told its number now, and had it right in four tries of four.

No real Google Doc had been read by then: the trial's docs came from a made-up Google on this PC, in the form its documentation gives.

### What is otherwise than planned

- **Tabs** are read one after another, each under its name, and `section` takes a heading or a tab.
- **The tool has `show_again` and `point`** as well: the list once more with nothing read again, and one point explained.
- **Points are numbered "(1)",** as the web chat starts a Markdown list at 1 again after each heading.
- **In a server's channel the model isn't given the points at all,** nor the doc's headings, only how many points there are.
- **Kept reviews go with the conversation** they were told in, when that is forgotten.
- **A doc may be named by its title,** and where no review came of it the code says so, not his model: [below](#the-first-try-on-a-real-doc).

### The first try on a real doc

On 1 January 2027, with the Docs API switched on, the owner asked him to proofread a Google Doc and gave its title. No doc was read, and two things were wrong:

- **He took links alone.** With a title his model called the tool, was refused, and didn't look for the doc with `search_drive_files`, as it was told it could. The tool now looks in their Drive itself (`files.list`, one GET, with the sign-in there is): the doc with that very title, or the only one that has all its words. Of more than one he asks which, by title and when each was last changed, and in a server's channel he names none. The list, with each doc's ID, is given him with their next message: told "the older one" of two with the same title, his model looked for that title again and had them choose again.
- **He made a review up.** Refused, his model wrote that it had concluded its review, with details out of a talk about the same story some days before. So where no review came of it the code says so, and why (`google_docs.TO_THEM`, `as_it_is`), and his own words are held back while he writes them. They are left out, save in three cases, where they come after it: another tool gave him something too, which they may be of; the refusal is Google's own (a sign-in that is wanted, say) and his to explain; or he did go through one doc and not the other. In the first two they are left out all the same if they tell of something as read.
- **And with no tool called at all,** on a message about a Google Doc: if he tells of it as read, the code says that none was opened. So it does where he only looked for the doc, or through what he remembers, and where he is asked "which is it?" and answered.

**The second try,** the same evening: to the first message he told of the doc again, with none opened; to the next he opened it, and gave 25 points in 49 seconds. Two ways past the check were open. It went by how he puts it, and "the prose is fine, but for the winter scenes" doesn't say that he read anything. And it watched "Google Doc" alone, not "my doc". So, since then:

- **What he tells is judged, not matched.** Where a message may be of a doc (`asks`) and nothing opened one, his model is asked one short question of its own (`JUDGE`): what the message wants, and what the answer does. If they want a doc read, and the answer neither asks for it nor says that it couldn't, it is made up. It takes about a second, and only on such a message.
- **Then he is sent once more to open it** (`DOC_UNOPENED`), that answer left out, unseen. If he makes it up again, the code says that none was opened, and what else he did in the turn, and nothing of his.
- **So he is where he asks for a title that they gave.** "Can you proofread The Lighthouse?" had his model ask which one, or say that it knew of none, 4 times of 4. Where they named nothing, it is his to ask.
- **A short message after that says which** ("the first one", "The Lighthouse"), and is watched as well, as long as what they wanted was a doc read.
- **He is told so beforehand too** (`TO_OPEN`): what was said of a doc before isn't the doc.
- **The note doesn't let him ask for the title.** Its first wording did ("if they named none, ask which"), and his model asked for it with the title in front of it, in 5 runs of 7. Now he always calls the tool, which finds the title in their whole message, and says itself where there is none: 7 of 7.
- **A title is found in a whole message only if all of it stands there,** word after word, of several the longest. A part of one isn't enough: "the Lighthouse doc today" opened "Today's errands".

**Why judged:** the first go at this was a list of what makes a request, and took "draft an email to Anna: could you review my Google Doc" for one, and replaced a right answer. Measured with his own model on pairs of message and answer, 42 of them not looked at while the question was written:

| How it is asked | Wrong |
|---|---|
| One question, "what does the answer do?" | 12 of 56 |
| What the message wants, and what the answer does (built) | 1 of 56, and 1 of 42 new ones |
| The same, with what was said before | 5 of 22 where that mattered, against 4 without it |
| The built one on short messages after "which one?" | 0 of 22 |

**What this can't do.** Of about 50 such answers one is judged wrong: a right one may be written anew, or one made up may stand. Where his model can't be asked, it goes by how he puts it (`claims`), and only for a Google Doc. "My story", where no doc is named, isn't watched at all. "My document" isn't either where they gave him a long text in their last three messages, or he wrote them one in his last, as it may be that; named, it is. And asked to go over a letter that he has just written, his model may look for it in their Drive, and say that it isn't there; it did so before this, too.

### Google's half: suggestions on a real doc

_R0's second half, run on the evening of 1 January 2027, on a doc the trial made for itself in the owner's Drive. They signed in for `drive.file` alone, for an hour, so none of their other docs could be reached._

| Asked | Found |
|---|---|
| Do all five kinds of request work marked `SUGGEST`? | Yes: words in, words out, a comment, a reply and a taking back. Remarks and changes can go in one request. |
| Is the doc's own text left alone? | Yes, after every write, letter for letter, in headings, bold words, a table and after an emoji. |
| How is a change shown? | New words put in after the old, and the old taken out, make one suggestion: *Replace: "was cut" with "were cut"*. The new words keep the old ones' bold. Several in one request stay apart, with a single space between them too. |
| Whose are they? | The account's that is signed in, by name. So, first, each began "Fritz:"; since then he has [an account of his own](#his-own-account-and-when-he-may). |
| If the doc has moved on? | Refused, with nothing done. A comment alone moves it on. Google's answer gives the revision to go on from. |
| If one request in a batch can't be done? | Nothing of the batch is. |
| Taking back | Everything went, comments and reasons too. One that had been accepted keeps its words; taking it back does no harm. |

**What it changes in the design:**

- **Two changes that touch become one suggestion,** and words put beside a pending suggestion go into it without a word said. So he joins the first himself, and keeps clear of the second, as planned.
- **In a comment, `*` and `_` turn into bold and italics.** They are taken out, as `@` is.
- **A comment's 2,048 units are bytes,** so "é" counts as two.
- **`drive.file` is enough for all of it.** Permission B would work as well as A.

**His own points on a made-up proposal,** the one from the first trial: 14 of them, in 49 seconds, on the doc in under one more. His 4 suggestions were all right. Of his 10 remarks 4 were sound: 65% called almost three quarters, a claim with nothing behind it, and two on wording. One saw that a total doesn't come out, and then added it up wrong himself (£19,500, for £18,900): code could work out the sums that he names. The other five were muddled, or said that something is repeated which isn't. **So on the doc he puts his changes to the words, and remarks only by their numbers,** when asked ("put 1, 3 and 7 on it").

**Not tried:** a doc that others can see, and what forgetting one sign-in does to the other, as that could end the one Fritz has. And a batch that half fails, which Google warns of, couldn't be brought about: the check after each write stays.

## Slices

| Slice | What | Needs |
|---|---|---|
| **R0** | **The trial, in two halves.** *His judgement:* **done,** [above](#what-the-trial-found). *Google:* **done,** [above](#googles-half-suggestions-on-a-real-doc). | Done |
| **R1** | **Critique in chat: built,** 1 January 2027. `google_docs.py`'s reading, the passes, the checks, `review_google_doc` without writing, the list beneath his reply. | The Docs API switched on |
| **R2** | **The key: built,** 1 January 2027, for an account of his own. `google_docs_key.py`'s sign-in, `python scripts/setup.py --google-docs`, `GOOGLE_DOCS_SUGGEST`; `google_mcp.py`'s `status` and `forget` know of it. Its step for the desktop app is R4's. | Done |
| **R3** | **On the doc: built,** 1 January 2027, [below](#r3-as-built). `google_docs_write.py`: suggestions, comments, reasons, the check, `mark_up_google_doc`, taking back. | Done |
| **R4** | **The desktop app and the words.** Settings › Google: the Docs API's button, a row *Let him suggest on your docs* with its own sign-in and switch. Everything that says he changes nothing there, put right. | R3 |

R1 is useful by itself, and everything up to it leaves Google read-only.

**What would have stopped it:** if R0 found that he misses most of the planted faults, or that more than about one in four of his changes makes the text worse, R1 was to be built for wording alone, or not at all. Neither came true.

### R3, as built

`google_docs_write.py` is the only module that writes. One function in it sends a write (`_suggest`). It always says `SUGGEST`, names the revision, and takes six kinds of request and no other. What is otherwise than planned:

- **The doc may be named by its whole title,** and not only by its link, as the owner chose. Part of a title isn't enough.
- **Two tools.** `review_google_doc` puts its points on a doc it has just gone through, where their message asks for that. `mark_up_google_doc` puts on points of a list they have had, and takes them back. Without `GOOGLE_DOCS_SUGGEST` neither writes.
- **Each paragraph knows where its words stand in the doc** (`Paragraph.places`). Checked against all of Google's answers kept from the trial: 825 stretches of text, each where it is said to be.
- **The doc's own quotes, dashes and spaces stay.** He goes through it with them made plain, and only what he changes is written anew, with quotes as the doc has them.
- **Google's lost answer isn't tried again.** He looks at the doc, counts what is new there of his, and says that.
- **When he says that it's there and it isn't,** the code adds a line beneath: nothing was put on a doc in answer to this message. That came up in the trial: asked for "the last one as well", which was there already, he said he had added it.
- **The end of a paragraph can have somebody's suggestion on it too,** or the whole of it, and his own beside that would have become one with theirs. So where suggestions wait is read from all that Google gives, and not from the words alone.
- **He is sent to do it, once.** In one try he answered "ok do the first one then" with "I have applied the first correction", and had called nothing. Now, where their message plainly asks and he has called neither tool, he is asked once more, with that reply left out. Only if he claims it again does the line above go beneath.
- **What they refused in the doc is no longer his:** the points on it are checked against the doc before each write and each taking back.

### His own account, and when he may

Two changes, made before any of this was pushed.

**His own account.** The owner asked whether a suggestion could stand under another name than their account's. Google has no way to say so: the author is whoever is signed in. So he has an account of his own, which the owner makes, signs in to once, and shares a doc with as an Editor. That is better in three ways. His suggestions can be told from the owner's. He can write on the docs they share with him, and on no other. And taking his key back leaves his reading alone, as it is another account's. What it asks of them: the account, and sharing each doc, or a folder. Reading stays with the owner's own sign-in.

- **What is his** on a doc, Google says (`author.me`). So nothing is kept of it but which docs, and he can take it back after a restart, or from another conversation.
- **Whether others can see a doc** is now: anybody but the owner and him.
- **A doc that isn't shared with him** has the critique all the same. Beneath it stands how to share it, and with which address.
- **The client** has to be *External* and *In production*. One made in Personal mode, as the desktop app's steps do, lets in the owner alone: R4 has that to solve.

**When he may.** The last check, by three reviewers with 30 probes, found his suggestions always in the right place, and the doc's own words never touched. But he wrote where he shouldn't have: at "dont put them on the doc" without its apostrophe, at a yes to some other question hours later, on the last doc where the message named another, and all six where "some of them" was asked for. Each came of the same thing: a list of words that ask, and a list of words that say no, and a message that was in neither. So it is turned round:

- **He writes at once only where the message is one of a few sentences that can mean nothing else** (`_request`), word for word and in their order. A sentence that is missing there costs a question, and never a write.
- **"Them", "the doc" and a bare number count only for what his last reply was of** (`Before`). With a link or a title, "your suggestions" counts whenever it is said.
- **Else his code asks,** at the end of his reply: *Shall I put my 4 changes of wording on "…", as suggestions?* Of three points or fewer it says what they are. A yes to it does exactly that, whatever his model makes of it. It stands for the next message alone, if that was sent after the question stood there, and for the very list that they were shown.
- **Which points, and which doc, are read from their message** by the code. His model's numbers count only towards a question.
- **Nothing is done, nor offered, where others read along.**
- **A message that isn't plainly of his points** is no longer held back or sent back to him: "write me a limerick" after a review was.

**Two more reviewers** went at that before it was pushed, one at when he writes and one at the rest, and each found ten faults. The rule was then that every word of a message had to be a known one, in any order. So "yes, but 2 only" was all but 2, "all good, thanks" was all of them, and "great, put that in the doc" was his points, where "that" was a sentence he had just written. An "ok" that waited while he read the doc was a yes to what he asked afterwards. Of the rest, the worst were these:

- He wrote on a doc after it was shared with him, and hadn't said that others could see it. Now he asks first, until he has said so.
- "Is there anything wrong in this doc?" was taken for "what did you put there?", and a review that he made up went through.
- "I have reviewed it and added my suggestions to the margins" wasn't seen to be untrue.
- His key couldn't be taken away once the setting was off, and a second account of his left the first one's key behind.

All twenty are mended, each with a test. Five million sentences made up of the words he knows, and of "not", "if", "who" and the like, had him take none for a request that holds a no or a question.

**Tried with his real model** and a pretend Google, in 21 conversations of 81 messages. Nothing was written that wasn't asked for in so many words, or said yes to. What went wrong was in what he said, and is mended:

- He said "I have included the final point in the document as well", and nothing had been put there: "included" wasn't on a list of such words. Now it's the other way round there too: whatever he says he did counts, but for what one does in reading and telling.
- Asked to take off "the one about the strap", he chose another, and the question said only its number. It now says what the points are, where there are three or fewer.
- He wrote the question out himself as well, so that it stood there twice. He is no longer told its words.
- "Did you put it on the doc?" had him go through the doc once more. Now he is told what of his is there.

**And once more with the new rule,** in 17 conversations of 65 messages. Again nothing was written that wasn't asked for, at "all good, thanks" and "great, put that in the doc" among others. Three things came up, and are mended:

- "Put all but 2 on the doc", asked when it wasn't sure, had him say "one moment while I attend to it", and nothing came of it. Now the code asks its question there as well, whatever he says.
- "I shall revert the changes to the document immediately", he said at "undo that", with nothing of his there. A promise that nothing comes of now has the same line beneath it as a claim that isn't so.
- "Review it, but don't write anything on it" ended on the question whether he should. Now nothing is asked.

What he still does: asked to put his suggestions on a cover letter that he had never seen, he asks about the doc that he had gone through. The question names it, so a no is enough.

**Not tried:** any of it on a real doc of the owner's, and the sign-in itself (`--google-docs`) with the real Google.

## What this plan doesn't do

- **No plain edits, ever,** not even where you ask for one: he suggests, you accept.
- **No accepting or rejecting,** his or anybody's.
- **No Sheets, Slides, Word files or PDFs.** Google's comments reach the first two as well, if you want them later.
- **No answering of comments** that others left.
- **No cloud model.** The doc stays between Google and this machine.

## Risks, ranked

1. **His critique disappoints.** It is a proofreader's, with about one remark in three off the mark. R1 is tried on a few docs of yours before anything is written on one.
2. **A suggestion that lands as an edit.** Google warns of it. The check finds it, and Google keeps the earlier version.
3. **People who share the doc are e-mailed.** Not known: R0 had nobody to share its doc with. So on a doc that others can see he gives the critique and asks before he writes. You may be e-mailed yourself, as his account is another than yours: each doc's *Tools › Notification settings* has that.
4. **Google closes his account,** as one made for a program. Nothing of yours is in it but what you share, and his reading doesn't depend on it.
5. **A doc somebody is typing in.** Google refuses the write, and he tries once more with what isn't there yet. He may end with half of it done, and says which half.
6. **Google changes it.** It has been out for three months.

## Questions only you can answer, with the defaults I'd take

1. ~~Which permission, A or B?~~ **A,** chosen on 1 January 2027, and then for an account of his own: every doc that is shared with it.
2. ~~May R0 run his model on docs I make up?~~ Yes, on 1 January 2027, and it's done.
3. **A reason under every suggestion,** or only in the chat? **Default: under each.** On a doc you share, others see it.
4. **A doc you share with others?** **Default: critique first, and he asks before he writes on it.**

## Decisions to record (proposed for `DECISIONS.md`, continuing from 105)

- **106.** Fritz writes on a Google Doc only as suggestions and comments, through one module that can build nothing else, and reads the doc again after each write to see that its own text is unchanged.
- **107.** workspace-mcp stays read-only. The permission to write is that of a Google account of Fritz's own, off by default, which the owner shares a doc with; workspace-mcp is never given its token.
- **108.** He writes on a doc, or takes back what he wrote, only where the owner's message is one of a few sentences that can mean nothing else and says which doc, or as a yes to the question that his code put to them in the reply before. His code decides that, and which points, by their words alone. On a doc that others can see he asks first, and where others read along he does neither.

## Sources (read 1 January 2027)

- **Google Docs API:** [release notes](https://developers.google.com/workspace/docs/release-notes) (7 July, 30 September and 12 October 2026); [Work with comments and suggestions](https://developers.google.com/workspace/docs/api/how-tos/suggestions); [documents.batchUpdate](https://developers.google.com/workspace/docs/api/reference/rest/v1/documents/batchUpdate), [documents.get](https://developers.google.com/workspace/docs/api/reference/rest/v1/documents/get), [requests](https://developers.google.com/workspace/docs/api/reference/rest/v1/documents/request) and [limits](https://developers.google.com/workspace/docs/api/limits); [permissions](https://developers.google.com/workspace/docs/api/auth).
- **Google's post:** [comments and suggestions in the Docs, Sheets and Slides APIs](https://workspaceupdates.googleblog.com/2026/09/programmatic-comment-and-suggestion.html), 30 September 2026.
- **The picker for desktop apps:** [overview](https://developers.google.com/workspace/drive/picker/guides/overview-desktop).
- **workspace-mcp 2.8.0, as installed here:** `gdocs/docs_tools.py`, `gdocs/docs_comments.py`, `gdocs/managers/batch_operation_manager.py`, `core/comments.py`, `auth/scopes.py`, `auth/permissions.py`; and its tools and sign-in link under the three sets of flags above.

## Appendix: index entry for `plans/README.md`

[30. Fritz reads your Google Doc, and marks it up](30-google-doc-review.md) — a review of a Google Doc, as critique in chat and, when asked, as suggested edits and comments on the doc itself, which Google has let programs make since 30 September 2026. Reading needs only the sign-in he has. Writing is done with a Google account of his own that you share a doc with, off by default, through one module that can only suggest and that checks the doc's own text after each write. The critique comes from his local model, so the first slice is a trial of how good it is. Slices R0–R4, written 1 January 2027. R1, the critique in chat, built the same day. Suggestions were tried that evening on a doc made for it, and work. R2 and R3, his own account's sign-in and the suggestions, built after that. Left: a first real doc, and R4, the desktop app's part. Decisions 106–108 proposed.
