"""companion_tts: a streaming reply cut into sentences for the desk to speak,
each let go once the next has begun, and said without what is for the eye."""
import unittest

from companion_tts import MIN_CHARS, SentenceChunker, speakable


def stream(deltas, restart_at=()):
    """Every sentence a chunker lets go of for `deltas`, flush included, and
    which came from flush."""
    chunker = SentenceChunker()
    said = []
    for i, delta in enumerate(deltas):
        said += chunker.feed(delta, restart=i in restart_at)
    tail = chunker.flush()
    return said, tail


class TestTheSentences(unittest.TestCase):
    def test_a_sentence_is_let_go_once_the_next_has_begun_and_the_last_at_the_end(self):
        chunker = SentenceChunker()
        self.assertEqual(chunker.feed("Good evening, sir. "), [], "the next has not begun: it may be the last")
        self.assertEqual(chunker.feed("It is "), ["Good evening, sir."])
        self.assertEqual(chunker.feed("half past nine."), [])
        self.assertEqual(chunker.flush(), ["It is half past nine."])
        self.assertEqual(chunker.flush(), [], "flushed is empty")

    def test_streamed_in_any_pieces_it_says_the_same(self):
        reply = "Good evening, sir. It is half past nine! Shall I draw the curtains? Very good."
        whole = stream([reply])
        for size in (1, 2, 3, 7, 13):
            pieces = [reply[i:i + size] for i in range(0, len(reply), size)]
            with self.subTest(size=size):
                self.assertEqual(stream(pieces), whole)
        said, tail = whole
        self.assertEqual(said, ["Good evening, sir.", "It is half past nine!", "Shall I draw the curtains?"])
        self.assertEqual(tail, ["Very good."])

    def test_a_short_sentence_waits_to_be_joined_to_the_next(self):
        self.assertEqual(MIN_CHARS, 12)
        said, tail = stream(["Yes. Mr. Fritz is here. Indeed it is so. Ok"])
        self.assertEqual(said, ["Yes. Mr. Fritz is here.", "Indeed it is so."])
        self.assertEqual(tail, ["Ok"], "the last is said whatever its length")
        self.assertEqual(stream(["Hm."]), ([], ["Hm."]))
        # Short ones held at the end are said with what is left.
        self.assertEqual(stream(["Indeed it is so. ", "Yes. ", "No"]), (["Indeed it is so."], ["Yes. No"]))

    def test_a_line_break_ends_a_sentence_too(self):
        said, tail = stream(["First line here\nSecond line here\n\n"])
        self.assertEqual((said, tail), (["First line here"], ["Second line here"]))

    def test_a_restart_drops_what_was_not_yet_let_go(self):
        """A new segment after a tool call, which the client clears. What was
        let go has been spoken and is not taken back."""
        said, tail = stream(["Let me look. ", "I shall check the", "It is nine o'clock. ", "Good."], restart_at=(2,))
        self.assertEqual(said, ["Let me look.", "It is nine o'clock."])
        self.assertEqual(tail, ["Good."])
        # A short one held for the next is dropped with it.
        said, tail = stream(["Hm. Ok", "It is nine o'clock now. Good."], restart_at=(1,))
        self.assertEqual((said, tail), (["It is nine o'clock now."], ["Good."]))

    def test_numbers_and_abbreviations_do_not_end_a_sentence(self):
        said, tail = stream(["It costs 3.50 pounds, e.g. at the shop. Indeed."])
        self.assertEqual(said, ["It costs 3.50 pounds, e.g. at the shop."])
        self.assertEqual(tail, ["Indeed."])
        said, tail = stream(["Dr. Watson and Mrs. Hudson are in. Vs. the rest."])
        self.assertEqual(said, ["Dr. Watson and Mrs. Hudson are in."])
        # Only the word before the stop counts, and a line break always ends one.
        self.assertEqual(stream(["I asked the good Mr.\nHe said yes, sir."]),
                         (["I asked the good Mr."], ["He said yes, sir."]))
        self.assertEqual(stream(["The answer is no. I won't, sir."]), (["The answer is no."], ["I won't, sir."]))

    def test_an_ellipsis_ends_one(self):
        said, tail = stream(["I suppose that I could… If you like, sir."])
        self.assertEqual((said, tail), (["I suppose that I could…"], ["If you like, sir."]))

    def test_a_numbered_item_is_one_sentence_said_without_its_number(self):
        reply = "Here are the steps:\n1. Open the door.\n2. Walk in.\n3. Sit down please.\n10. Rest."
        whole = stream([reply])
        self.assertEqual(whole, (["Here are the steps:", "Open the door.", "Walk in. Sit down please."], ["10. Rest."]),
                         "ten doesn't follow three: it is said, whatever it is")
        for size in (1, 2, 5):
            with self.subTest(size=size):
                self.assertEqual(stream([reply[i:i + size] for i in range(0, len(reply), size)]), whole)
        # Only at the start of a line: mid-line, a number's stop ends a sentence.
        said, tail = stream(["I counted them all, sir. 7. That was the score."])
        self.assertEqual(said, ["I counted them all, sir."])
        self.assertEqual(tail, ["7. That was the score."], "a number after a sentence is said")
        # A new segment, and a flushed chunker, begin a reply again: its first
        # words can be a number, and an item before it is none of this one's.
        said, tail = stream(["As it is, sir:\n1. Let me look. Hm", "2. Open it now please."], restart_at=(1,))
        self.assertEqual((said, tail), (["As it is, sir:", "Let me look."], ["2. Open it now please."]))
        chunker = SentenceChunker()
        chunker.feed("As it is, sir:\n1. I counted them all, sir. Hm")
        chunker.flush()
        self.assertEqual(chunker.feed("2. Open it now please. And then sit."), ["2. Open it now please."])

    def test_an_answer_that_is_a_number_is_said(self):
        """At the start of a line it was taken for an item's, and left out:
        "What is twelve times twelve?" was answered without the answer."""
        for reply, said in (
            ("144. Will there be anything else, sir?", (["144. Will there be anything else, sir?"])),
            ("1969. A fine year for the moon, sir.", ["1969. A fine year for the moon, sir."]),
            ("7. I counted them twice.", ["7. I counted them twice."]),
            ("1. Only the one, sir.", ["1. Only the one, sir."]),
            ("The year, sir?\n1066. The Battle of Hastings.", ["The year, sir?", "1066. The Battle of Hastings."]),
            ("Twelve sevens, sir?\n84. A trifle.", ["Twelve sevens, sir?", "84. A trifle."]),
            ("Your list, sir:\n1. Milk and eggs.\n2. A lemon cake.\nIn all, sir:\n12. Quite a few of them.",
             ["Your list, sir:", "Milk and eggs.", "A lemon cake.", "In all, sir:", "12. Quite a few of them."]),
            ("It is quite clear.\n**144.** Nothing more to it.", ["It is quite clear.", "144. Nothing more to it."]),
            ("\n\n1. Only the one, sir.", ["1. Only the one, sir."]),
            ("How many of them, sir? 1.", ["How many of them, sir?", "1."]),
            ("How many are left, sir?\n0. None at all.", ["How many are left, sir?", "0. None at all."]),
            ("See the manual (p. 12) for more, sir.", ["See the manual (p. 12) for more, sir."]),
            ("He was there (Dec. 24) with No. 5 of them.", ["He was there (December 24) with No. 5 of them."]),
            # One that begins a list goes with its own item.
            ("1. Apples\n2. Pears\n3. Plums", ["1. Apples, 2. Pears", "3. Plums"]),
        ):
            for size in (1, 3, len(reply)):
                with self.subTest(reply=reply, size=size):
                    sentences, tail = stream([reply[i:i + size] for i in range(0, len(reply), size)])
                    self.assertEqual(sentences + tail, said)

    def test_items_are_numbered_from_one_and_again(self):
        for reply, said in (
            ("Mornings, sir:\n1. Tea and toast.\n2. The morning papers.\nEvenings, sir:\n1. Dinner at eight.\n2. A good book.",
             ["Mornings, sir:", "Tea and toast.", "The morning papers.", "Evenings, sir:", "Dinner at eight.", "A good book."]),
            ("In short, sir:\n1. First of all.\n   1. And within it.\n2. Second of all.\n3. Third of all.",
             ["In short, sir:", "First of all.", "And within it.", "Second of all.", "Third of all."]),
            ("In short, sir:\n1. First of all.\n2. Second of all.\n   1. And within it.\n3. Third of all.",
             ["In short, sir:", "First of all.", "Second of all.", "And within it.", "Third of all."]),
            # A number is an item's only where a line begins.
            ("So it is. 1. 2. Tea is served.", ["So it is. 1.", "2. Tea is served."]),
            ("Tea is served. **\n1.", ["Tea is served."]),
            # One a reply begins with has all of its numbers said, or none.
            ("1. Open the door.\n2. Walk right in.\n3. Sit down please.", ["1. Open the door.", "2. Walk right in.", "3. Sit down please."]),
        ):
            with self.subTest(reply=reply):
                sentences, tail = stream([reply])
                self.assertEqual(sentences + tail, said)

    def test_a_lists_short_items_are_not_said_in_one_breath(self):
        for reply, said in (
            ("Your list, sir:\n- Tea\n- Milk\n- Eggs, \"fresh\"\n- \"Ham!\"\n- Cheese",
             ["Your list, sir:", "Tea, Milk, Eggs, \"fresh\"", "\"Ham!\" Cheese"]),
            ("# Today\nTea.", ["Today, Tea."]),
        ):
            with self.subTest(reply=reply):
                sentences, tail = stream([reply])
                self.assertEqual(sentences + tail, said)

    def test_code_is_left_as_it_is(self):
        reply = "Use `$1` for $5, sir.\n```sh\necho $1 at 10:00\n```\nIt costs $5 then."
        for size in (1, 7, len(reply)):
            with self.subTest(size=size):
                sentences, tail = stream([reply[i:i + size] for i in range(0, len(reply), size)])
                self.assertEqual(sentences + tail, ["Use $1 for 5 dollars, sir.", "echo $1 at 10:00", "It costs 5 dollars then."])

    def test_a_list_he_began_anew_is_forgotten(self):
        sentences, tail = stream(["Your list, sir:\n1. Milk and eggs.\n2. A lemon", "2. Quite enough, sir."], restart_at=(1,))
        self.assertEqual((sentences, tail), (["Your list, sir:", "Milk and eggs."], ["2. Quite enough, sir."]))

    def test_a_months_stop_before_a_number_ends_nothing(self):
        for reply, said in (
            ("We dine on Dec. 24 at eight, sir. Shall I book?", ["We dine on December 24 at eight, sir.", "Shall I book?"]),
            ("I have spoken to Jan. She is well, sir.", ["I have spoken to Jan.", "She is well, sir."]),
        ):
            for size in (1, len(reply)):
                with self.subTest(reply=reply, size=size):
                    sentences, tail = stream([reply[i:i + size] for i in range(0, len(reply), size)])
                    self.assertEqual(sentences + tail, said)

    def test_nothing_to_say_says_nothing(self):
        self.assertEqual(stream(["", "   ", "\n\n", "**", "`"]), ([], []))

    def test_marks_left_at_the_end_keep_the_last_sentence_for_the_end(self):
        """A trailing fence or bold mark is nothing to say: the sentence before
        it is still the last, and comes from flush."""
        chunker = SentenceChunker()
        self.assertEqual(chunker.feed("Here it is, sir.\n```"), [])
        self.assertEqual(chunker.flush(), ["Here it is, sir."])


class TestWhatIsSpeakable(unittest.TestCase):
    def test_marks_links_headings_and_bullets_are_for_the_eye(self):
        for text, said in (
            ("**Indeed**, sir: see [the log](https://example.com/log).", "Indeed, sir: see the log."),
            ("Go to https://example.com/a?b=c now.", "Go to a link now."),
            ("<https://example.com>", "a link"),
            ("See https://bbc.co.uk/weather, sir.", "See a link, sir."),
            ("Visit https://example.com.", "Visit a link."),
            ("Check <https://example.com/x>. Then (https://x.y/z).", "Check a link. Then (a link)."),
            ("Did you see https://x.y/z?", "Did you see a link?"),
            ("Visit https://example.com… Then", "Visit a link… Then"),
            ('He said "go to https://example.com." Then', 'He said "go to a link." Then'),
            ("It is at https://x.y/z”, sir [or https://x.y/w]", "It is at a link”, sir [or a link]"),
            ("At https://bbc.co.uk/weather<br>now", "At a link<br>now"),
            # Brackets and quotes it holds are its own; one it didn't open is not.
            ("Ollama is at http://[::1]:11434. Shall I?", "Ollama is at a link. Shall I?"),
            ("Fetch https://x.y/items?filter[status]=open&ids[]=1 now.", "Fetch a link now."),
            ("Read https://en.wikipedia.org/wiki/Mercury_(planet)#Orbit now", "Read a link now"),
            ("(see https://en.wikipedia.org/wiki/Mercury_(planet)) and so on", "(see a link) and so on"),
            ("[see https://x.y/w]", "[see a link]"),
            ("Try https://x.y/it's-here, sir.", "Try a link, sir."),
            ("Visit **<https://example.com>** or `https://x.y/z.`", "Visit a link or a link."),
            ("The docs at https://example.com—they are good", "The docs at a link—they are good"),
            ("The table is at https://en.wikipedia.org/wiki/2023–24_Premier_League, sir.", "The table is at a link, sir."),
            ("Read https://github.com/ollama/…/README.md now.", "Read a link now."),
            ("See <https://en.wikipedia.org/wiki/A—B>, sir.", "See a link, sir."),
            ("See [Mercury](https://en.wikipedia.org/wiki/Mercury_(planet)), sir.", "See Mercury, sir."),
            ("```python\nprint(1)\n```", "print(1)"),
            ("~~~\nls\n~~~", "ls"),
            ("```ls``` lists them", "ls lists them"),
            ("## The plan", "The plan"),
            ("- buy the milk", "buy the milk"),
            ("1. first things", "first things"),
            ("> as he said", "as he said"),
            ("Run `ls -la` and ~~not~~ this", "Run ls -la and not this"),
            ("  lots   of\tspace  ", "lots of space"),
        ):
            with self.subTest(text=text):
                self.assertEqual(speakable(text), said)

    def test_what_is_written_otherwise_than_said_is_put_in_words(self):
        """espeak-ng reads "$12.75" as "dollar twelve point seven five", "Dec"
        as "deck" and "5:00 PM" as "five zero zero P M"."""
        for text, said in (
            ("It costs $12.75.", "It costs 12 dollars and 75 cents."),
            ("£3.50, sir, or €20", "3 pounds and 50 pence, sir, or 20 euros"),
            ("£0.50 or $0.01 or £0.01", "50 pence or 1 cent or 1 penny"),
            ("$1, $1.00, $1.05, $0", "1 dollar, 1 dollar, 1 dollar and 5 cents, 0 dollars"),
            ("$0.00", "0 dollars"),
            ("$1,250, and $3.499 a gallon", "1,250 dollars, and 3.499 dollars a gallon"),
            ("$1.2 million, $5k, £3bn", "1.2 million dollars, 5 thousand dollars, 3 billion pounds"),
            ("$5 million dollars", "5 million dollars"),
            ("$20-30, $20–$30 or US$5", "20 to 30 dollars, 20 to 30 dollars or 5 dollars"),
            ("$5/month, 3 times/week, day/night", "5 dollars per month, 3 times per week, day/night"),
            ("15 km/h, 30mph, 1 km, 0.5 km", "15 kilometres per hour, 30 miles per hour, 1 kilometre, 0.5 kilometres"),
            ("72°F, 21 °C, 45°", "72 degrees Fahrenheit, 21 degrees Celsius, 45°"),
            ("5 min, 1 hr, 5-10 mins", "5 minutes, 1 hour, 5 to 10 minutes"),
            ("3-5 PM, 11–1 PM, 9 AM - 5 PM", "3 to 5 PM, 11 to 1 PM, 9 AM to 5 PM"),
            ("5:00 PM, 5:00 p.m., 12:00 AM", "5 PM, 5 p.m., 12 AM"),
            ("10:00, 09:05, 20:00, 20:17, 00:00", "10 o'clock, 09:05, 8 PM, 20:17, midnight"),
            ("9:30–11:00, 22:00-06:00, runs 9:00 - 17:00", "9:30 to 11 o'clock, 10 PM to 6 AM, runs 9 o'clock to 5 PM"),
            ("9 a.m. - 5 p.m., 10:30-11, John 3:16-18", "9 a.m. to 5 p.m., 10:30 to 11, John 3:16 to 18"),
            ("3-5 days, 20–30%, 5-10km, 2-3 business days", "3 to 5 days, 20 to 30%, 5 to 10 kilometres, 2 to 3 business days"),
            ("pages 3-5, Dec 24-26, 24–26 December, 1914-1918", "pages 3 to 5, December 24 to 26, 24 to 26 December, 1914 to 1918"),
            ("$20 - $30, a $20-30 gift, $20 - $5 = $15", "20 to 30 dollars, a 20 to 30 dollar gift, 20 dollars - 5 dollars = 15 dollars"),
            ("a $50 note, A $5.50 tea, a $1.2 million deal", "a 50 dollar note, A 5 dollar and 50 cent tea, a 1.2 million dollar deal"),
            ("$20-a-head, a $20 billion-dollar deal, $5-dollar", "20 dollar-a-head, a 20 billion-dollar deal, 5-dollar"),
            ("a 10 min walk, a 5-10 min walk, a 5-ft wall", "a 10 minute walk, a 5 to 10 minute walk, a 5 foot wall"),
            ("a brisk 10-min walk", "a brisk 10 minute walk"),
            ("Rent: $500 - 1 Jan", "Rent: 500 dollars - 1 January"),
            ("Tea is $4 - 20 cups", "Tea is 4 dollars - 20 cups"),
            ("On Dec 24, 24 Dec. or the 3rd Sept, sir.", "On December 24, 24 December or the 3rd September, sir."),
            ("Tue, Dec 24 and Sat 26 December", "Tuesday, December 24 and Saturday 26 December"),
            ("2026-12-24 or 2026-12-24T09:30", "24 December 2026 or 24 December 2026 at 09:30"),
            ("~20 GB, ~$5, 24/7", "about 20 GB, about 5 dollars, 24 7"),
            ("Tea w/ milk, w/o sugar, and/or cake", "Tea with milk, without sugar, and or cake"),
        ):
            with self.subTest(text=text):
                self.assertEqual(speakable(text), said)

    def test_what_may_mean_two_things_stays(self):
        for text in ("They won 3-2.", "5 - 3 = 2", "3 - 5 = -2", "Call 555-1234.", "Call 1-800-555-0199.", "A 3-4-5 triangle",
                     "3/4 of it", "COVID-19 and the RTX 4090-Ti", "It was 1:00:00 long.", "2026-13-24", "GW2 v1.2.3",
                     "I like the Sun 8 minutes old", "Jan and May march in", "5 m or 12g", "25:00", "13:00 PM",
                     # A dash alone says nothing, nor do numbers that fall.
                     "Day 1 - 3 meetings", "Room 3 - 5 PM", "Bus 5 – 10 minutes away", "What is 10 - 15?", "10-15 equals -5",
                     "The 7-11 lost 1-2", "Boeing 737-800", "Call 01632-960123", "order #1914-1918", "a[0-9]", "10-5 days", "10-15 = -5",
                     "4:00 left in it", "09:30:00+02:00", "09:30:00-05:00", "a 20:00 timer", "The track runs 4:00.", "3:00 minutes", "in the $20s", "$1.2.3", "$20-5", "Sat down at 9", "w/e",
                     "Between 9-5 and 2023-24", "~/notes", "1,200 of 1969's"):
            with self.subTest(text=text):
                self.assertEqual(speakable(text), text)

    def test_a_number_without_end_is_no_trouble(self):
        """Python makes no number of more than 4300 figures."""
        for text in ("1" * 5000 + ". Quite so.", "Your list, sir:\n" + "1" * 5000 + ". Quite so.", "$" + "1" * 5000 + ".00", "1" * 5000 + "-" + "2" * 5000 + " days"):
            sentences, tail = stream([text])
            self.assertIn("1" * 5000, "".join(sentences + tail))

    def test_streamed_markdown_is_said_plainly(self):
        said, tail = stream(["**Good** evening, ", "sir. See [the ", "notes](https://x.y/z). ", "`Done`."])
        self.assertEqual(said, ["Good evening, sir.", "See the notes."])
        self.assertEqual(tail, ["Done."])
        # A fence's language is not said; inline code with three ticks is.
        said, tail = stream(["Here is the code:\n```python\n", "print('hi there')\n```\n", "Use ```ls``` too."])
        self.assertEqual((said, tail), (["Here is the code:", "print('hi there')"], ["Use ls too."]))


if __name__ == "__main__":
    unittest.main()
