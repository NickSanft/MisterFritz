"""
What the web chat's page shows of a conversation after a trim (plan 27, no.
104). He is shown the last dozen messages of it from then on, and a refresh of
the page showed as few, where the README promises the last forty. The others
are in the checkpoints from before the trim, until it is forgotten.

The real graph's state, the real checkpointer and the real trim; no model.
"""
import itertools
import unittest
from unittest.mock import patch

from langchain_core.messages import AIMessage, HumanMessage

import admin_panel
import gw2_tools
import mister_fritz
import privacy

_PEOPLE = itertools.count(1)


class TestWhatWasSaidSoFar(unittest.TestCase):
    def setUp(self):
        self.who = f"web-said-so-far-{next(_PEOPLE)}"
        self.config = {"configurable": {"thread_id": self.who}, "metadata": {"user_id": self.who}}
        self.addCleanup(mister_fritz.checkpointer.delete_thread, self.who)

    def say(self, first, last, **more):
        """Questions `first` to `last`, each answered, each turn committed; and
        a trim where one is due."""
        for n in range(first, last + 1):
            for message in (HumanMessage(f"question {n}"), AIMessage(f"answer {n}", **more)):
                mister_fritz.app.update_state(self.config, {"messages": [message]})
            state = mister_fritz.app.get_state(self.config).values
            if mister_fritz.should_continue(state) == mister_fritz.SUMMARIZE_CONVERSATION_NODE:
                with patch.object(mister_fritz, "_summarize_and_profile"), patch.object(mister_fritz, "SUMMARIZE_ASYNC", False):
                    mister_fritz.app.update_state(self.config, mister_fritz.summarize_conversation(state, self.config))

    def shown(self, limit=40):
        return [m["content"] for m in admin_panel._load_chat_history(self.who, limit)]

    @staticmethod
    def said(first, last):
        return [f"{what} {n}" for n in range(first, last + 1) for what in ("question", "answer")]

    def test_a_refresh_after_a_trim_shows_it_all_the_same(self):
        self.say(1, 16)
        his = mister_fritz.app.get_state(self.config).values["messages"]
        self.assertLess(len(his), 32, "it was trimmed")
        self.assertEqual(self.shown(), self.said(1, 16))

    def test_the_last_forty_through_several_trims(self):
        self.say(1, 45)
        self.assertEqual(self.shown(), self.said(26, 45))
        self.assertEqual(self.shown(limit=6), self.said(43, 45))

    def test_one_that_was_forgotten_isnt_shown_again(self):
        self.say(1, 16)
        privacy.forget_conversation(self.who, self.who)
        self.assertEqual(self.shown(), [])
        self.say(17, 18)
        self.assertEqual(self.shown(), self.said(17, 18))

    def test_nobody_elses(self):
        self.say(1, 2)
        mine, self.who = self.who, f"{self.who}0"
        self.assertEqual(self.shown(), [])
        self.who = mine
        self.assertEqual(self.shown(), self.said(1, 2))

    def test_guild_wars_2_is_kept_from_the_page_before_a_trim_as_after(self):
        """A thread linked to Discord's holds answers its page may not show."""
        self.say(1, 1)
        self.say(2, 2, additional_kwargs={"gw2": True})
        self.say(3, 16)
        with patch.object(gw2_tools, "gate", return_value=False):
            self.assertEqual(self.shown(), self.said(1, 1) + self.said(3, 16))
        with patch.object(gw2_tools, "gate", return_value=True):
            self.assertEqual(self.shown(), self.said(1, 16))


if __name__ == "__main__":
    unittest.main()
