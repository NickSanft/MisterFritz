"""main_telegram's handlers: new messages only."""

import ast
import importlib.util
import pathlib
import unittest
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

from bot_adapters import split_into_chunks

_HAS_TELEGRAM = importlib.util.find_spec("telegram") is not None
_SOURCE = pathlib.Path(__file__).resolve().parent.parent / "main_telegram.py"


class TestOnlyNewMessages(unittest.TestCase):
    """From v20 the TEXT and VOICE filters also match an edit and a channel
    post, which carry no update.message: the handlers crashed on both."""

    def test_every_handler_s_filter_starts_with_new_messages(self):
        """Read from the source: python-telegram-bot is an extra."""
        handlers = [node for node in ast.walk(ast.parse(_SOURCE.read_text(encoding="utf-8")))
                    if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "MessageHandler"]
        self.assertEqual(len(handlers), 2)
        for handler in handlers:
            with self.subTest(handler=ast.unparse(handler)):
                self.assertTrue(ast.unparse(handler.args[0]).startswith("filters.UpdateType.MESSAGE & "))

    @unittest.skipUnless(_HAS_TELEGRAM, "python-telegram-bot is not installed")
    def test_an_edit_or_a_post_reaches_no_handler(self):
        from telegram import Chat, Message, Update, User

        import main_telegram
        app = MagicMock()
        with patch.object(main_telegram, "TELEGRAM_BOT_TOKEN", "123:abc"), \
                patch.object(main_telegram, "validate_config"), \
                patch.object(main_telegram.brain_lock, "hold"), \
                patch.object(main_telegram.google_mcp, "start"), \
                patch.object(main_telegram.gw2_items, "start"), \
                patch.object(main_telegram, "start_metrics_server") as metrics, \
                patch.object(main_telegram, "let_go_at_the_end", side_effect=lambda: metrics.assert_called_once_with()) as lets_go, \
                patch.object(main_telegram, "Application") as application:
            application.builder.return_value.token.return_value.build.return_value = app
            main_telegram.main()
        lets_go.assert_called_once_with()
        text_handler, voice_handler = [c.args[0] for c in app.add_handler.call_args_list]
        message = Message(message_id=1, date=datetime.now(timezone.utc), chat=Chat(id=1, type="private"),
                          from_user=User(id=2, first_name="Ana", is_bot=False), text="hello")
        self.assertTrue(text_handler.check_update(Update(update_id=1, message=message)))
        for update in (Update(update_id=2, edited_message=message), Update(update_id=3, channel_post=message),
                       Update(update_id=4, edited_channel_post=message)):
            with self.subTest(update=sorted(update.to_dict().keys() - {"update_id"})):
                self.assertFalse(text_handler.check_update(update))
                self.assertFalse(voice_handler.check_update(update))


class TestTheWholeReply(unittest.IsolatedAsyncioTestCase):
    """A legendary's plan was cut at 4,096 characters, and nothing said."""

    async def test_a_long_one_goes_in_pieces(self):
        tree = ast.parse(_SOURCE.read_text(encoding="utf-8"))
        [found] = [node for node in tree.body if isinstance(node, ast.AsyncFunctionDef) and node.name == "_reply"]
        most = next(ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
                    and node.targets[0].id == "TELEGRAM_MAX")
        self.assertLessEqual(most, 4096)
        space = {"Update": object, "split_into_chunks": split_into_chunks, "TELEGRAM_MAX": most,
                 "_reply_options": lambda user: {"to": user}}
        exec(compile(ast.Module(body=[found], type_ignores=[]), "main_telegram.py", "exec"), space)
        for reply in ("Short, sir.", "\n".join(f"- line {i} of the plan" for i in range(600))):
            update = MagicMock()
            update.message.reply_text = AsyncMock()
            await space["_reply"](update, reply, "telegram-1")
            sent = update.message.reply_text.await_args_list
            self.assertEqual("\n".join(c.args[0] for c in sent).split(), reply.split())
            self.assertTrue(all(len(c.args[0]) <= most and c.kwargs == {"to": "telegram-1"} for c in sent))
            self.assertEqual(len(sent) > 1, len(reply) > most)
        # And both handlers send by it.
        source = _SOURCE.read_text(encoding="utf-8")
        self.assertEqual(source.count("await _reply(update, reply, user_id)"), 2)
        self.assertNotIn("reply[:", source)


if __name__ == "__main__":
    unittest.main()
