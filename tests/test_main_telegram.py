"""main_telegram's handlers: new messages only, and each of those answered."""

import ast
import importlib.util
import pathlib
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

from ollama_recovery import OllamaAway

_HAS_TELEGRAM = importlib.util.find_spec("telegram") is not None
_SOURCE = pathlib.Path(__file__).resolve().parent.parent / "main_telegram.py"


def _started(main_telegram):
    """The application `main_telegram` starts, which polls nothing."""
    app = MagicMock()
    with patch.object(main_telegram, "TELEGRAM_BOT_TOKEN", "123:abc"), \
            patch.object(main_telegram, "validate_config"), \
            patch.object(main_telegram.brain_lock, "hold"), \
            patch.object(main_telegram.google_mcp, "start"), \
            patch.object(main_telegram.gw2_items, "start"), \
            patch.object(main_telegram.gw2_achievements, "start"), \
            patch.object(main_telegram.traces, "tidy"), \
            patch.object(main_telegram.uploads, "sweep"), \
            patch.object(main_telegram, "start_metrics_server") as metrics, \
            patch.object(main_telegram, "let_go_at_the_end", side_effect=lambda: metrics.assert_called_once_with()) as lets_go, \
            patch.object(main_telegram, "Application") as application:
        application.builder.return_value.token.return_value.build.return_value = app
        main_telegram.main()
    lets_go.assert_called_once_with()
    return app


class TestOnlyNewMessages(unittest.TestCase):
    """From v20 the TEXT and VOICE filters also match an edit and a channel
    post, which carry no update.message: the handlers crashed on both."""

    def test_every_handler_s_filter_starts_with_new_messages(self):
        """Read from the source: python-telegram-bot is an extra. A command's
        filter has edits in it unless it is given one."""
        calls = [node for node in ast.walk(ast.parse(_SOURCE.read_text(encoding="utf-8"))) if isinstance(node, ast.Call)]
        handlers = [node for node in calls if getattr(node.func, "id", None) == "MessageHandler"]
        self.assertEqual(len(handlers), 3)
        for handler in handlers:
            with self.subTest(handler=ast.unparse(handler)):
                self.assertTrue(ast.unparse(handler.args[0]).startswith("filters.UpdateType.MESSAGE & "))
        [commands] = [node for node in calls if getattr(node.func, "id", None) == "CommandHandler"]
        self.assertEqual([ast.unparse(k.value) for k in commands.keywords if k.arg == "filters"], ["filters.UpdateType.MESSAGE"])

    @unittest.skipUnless(_HAS_TELEGRAM, "python-telegram-bot is not installed")
    def test_an_edit_or_a_post_reaches_no_handler(self):
        from telegram import Chat, Message, MessageEntity, PhotoSize, Update, User

        import main_telegram
        app = _started(main_telegram)
        text_handler, voice_handler, help_handler, rest_handler = handlers = [c.args[0] for c in app.add_handler.call_args_list]

        def sent(chat="private", **what):
            message = Message(message_id=1, date=datetime.now(timezone.utc), chat=Chat(id=1, type=chat),
                              from_user=User(id=2, first_name="Ana", is_bot=False), **what)
            message.set_bot(MagicMock(username="fritz_bot"))
            return message

        def takes(message):
            """The first of them that does, as Application goes through them."""
            return next((h for h in handlers if h.check_update(Update(update_id=1, message=message)) not in (None, False)), None)
        command = [MessageEntity(type="bot_command", offset=0, length=5)]
        photo = (PhotoSize(file_id="1", file_unique_id="1", width=9, height=9),)
        for message, handler in ((sent(text="hello"), text_handler), (sent("group", text="hello"), text_handler),
                                 (sent(text="/help", entities=command), help_handler), (sent(text="/poll", entities=command), rest_handler),
                                 (sent(photo=photo, caption="what is it?"), rest_handler), (sent("group", photo=photo), None)):
            self.assertIs(takes(message), handler, message)
        message = sent(text="hello")
        for update in (Update(update_id=2, edited_message=message), Update(update_id=3, channel_post=message),
                       Update(update_id=4, edited_channel_post=message)):
            with self.subTest(update=sorted(update.to_dict().keys() - {"update_id"})):
                for handler in handlers:
                    self.assertFalse(handler.check_update(update))


def _loaded():
    """main_telegram itself, over a stand-in where its library isn't there."""
    spec = importlib.util.spec_from_file_location("main_telegram_under_test", _SOURCE)
    module = importlib.util.module_from_spec(spec)
    stand_ins = {} if _HAS_TELEGRAM else {"telegram": MagicMock(), "telegram.ext": MagicMock()}
    with patch.dict(sys.modules, stand_ins), patch("observability.init_logging"):
        spec.loader.exec_module(module)
    return module


class TestEveryMessageIsAnswered(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        cls.main = _loaded()

    def setUp(self):
        self.answer = {"text": "Good evening, sir.", "image_paths": []}
        for name, value in (("ask_stuff", MagicMock(side_effect=lambda *_, **__: self.answer)),
                            ("transcribe", MagicMock(return_value="how is the tide")),
                            ("identity_store", MagicMock()), ("_reply_options", lambda user: {"to": user})):
            patched = patch.object(self.main, name, value)
            patched.start()
            self.addCleanup(patched.stop)
        self.message = MagicMock(text=None, media_group_id=None, reply_text=AsyncMock(), reply_photo=AsyncMock())
        self.update = MagicMock(message=self.message)
        self.update.effective_user.id = 7
        self.context = MagicMock(chat_data={})
        self.context.bot.get_file = AsyncMock(return_value=MagicMock(download_to_drive=AsyncMock()))

    def said(self):
        return [c.args[0] for c in self.message.reply_text.await_args_list]

    async def test_he_is_told_when_it_was_sent(self):
        """It may have waited while he wrote something else to them."""
        self.message.date = datetime(2027, 1, 1, 18, 22, tzinfo=timezone.utc)
        for handler in (self.main.handle_text, self.main.handle_voice):
            await handler(self.update, self.context)
            self.assertEqual(self.main.ask_stuff.call_args.kwargs["sent_at"], self.message.date.timestamp())

    async def test_a_long_reply_goes_in_pieces(self):
        """A legendary's plan was cut at 4,096 characters, and nothing said."""
        self.assertLessEqual(self.main.TELEGRAM_MAX, 4096)
        for reply in ("Short, sir.", "\n".join(f"- line {i} of the plan" for i in range(600))):
            for handler, before in ((self.main.handle_text, 1), (self.main.handle_voice, 0)):
                self.message.reply_text.reset_mock()
                self.answer = {"text": reply, "image_paths": []}
                await handler(self.update, self.context)
                sent = self.message.reply_text.await_args_list[before:]
                with self.subTest(handler=handler.__name__, length=len(reply)):
                    self.assertEqual("\n".join(c.args[0] for c in sent).split(), reply.split())
                    self.assertTrue(all(len(c.args[0]) <= self.main.TELEGRAM_MAX and c.kwargs == {"to": "telegram-7"} for c in sent))
                    self.assertEqual(len(sent) > 1, len(reply) > self.main.TELEGRAM_MAX)

    async def test_and_the_pictures_he_made(self):
        """He said one was there, and it was nowhere."""
        with tempfile.TemporaryDirectory() as folder:
            made = pathlib.Path(folder, "cat.png")
            made.write_bytes(b"a cat")
            self.answer = {"text": "There you are, sir.", "image_paths": [str(made)]}
            shown = []
            self.message.reply_photo.side_effect = lambda picture: shown.append(picture.read())
            await self.main.handle_text(self.update, self.context)
            await self.main.handle_voice(self.update, self.context)
        self.assertEqual(shown, [b"a cat"] * 2)

    async def test_a_failure_is_said(self):
        """He was thinking for ever."""
        _started(self.main).add_error_handler.assert_called_once_with(self.main.handle_error)
        self.context.error = RuntimeError("the secret of it")
        with self.assertLogs("bot_adapters", "ERROR"):
            await self.main.handle_error(self.update, self.context)
        [said] = self.said()
        self.assertIn("did not go to plan", said)
        self.assertNotIn("secret", said)
        self.message.reply_text.reset_mock()
        self.context.error = OllamaAway("not there")
        with self.assertLogs("bot_adapters", "ERROR"):
            await self.main.handle_error(self.update, self.context)
        self.assertIn(OllamaAway("not there").to_anyone, self.said()[0])
        # Nor is it raised again where that can't be said, or nobody is there to tell.
        self.message.reply_text.side_effect = OSError("no network")
        with self.assertLogs(level="WARNING"):
            await self.main.handle_error(self.update, self.context)
            await self.main.handle_error(None, self.context)

    async def test_what_he_cant_read_he_says_once(self):
        await self.main.handle_the_rest(self.update, self.context)
        self.assertEqual(self.said(), [self.main.CANT_READ_THAT])
        self.message.media_group_id = "12"
        for _ in range(3):
            await self.main.handle_the_rest(self.update, self.context)
        self.assertEqual(len(self.said()), 2, "an album is one thing")
        await self.main.handle_help(self.update, self.context)
        self.message.text = "/weather"
        await self.main.handle_the_rest(self.update, self.context)
        self.assertEqual(self.said()[2:], [self.main.WHAT_HE_DOES_HERE, self.main.NO_SUCH_COMMAND])


if __name__ == "__main__":
    unittest.main()
