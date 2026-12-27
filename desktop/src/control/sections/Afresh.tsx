/**
 * A new conversation, in Settings › About you (plan 27): without Discord's
 * /forget conversation, one that had gone astray could be left only by having
 * him forget everything. His brain deletes this desk's, through his window
 * (the shell's `begin_afresh`), whoever runs it, and says so.
 */
import { createMemo, createSignal, Show, type JSX } from "solid-js";
import type { LinkStatus } from "../../shared/companion";
import { Act, Confirm, createRefusals, Row } from "../layout";

export interface AfreshProps {
  link: LinkStatus | null;
  /** What he said once it was begun; it throws why it wasn't. */
  begin(): Promise<string>;
}

export function Afresh(props: AfreshProps): JSX.Element {
  const [asking, setAsking] = createSignal(false);
  const [busy, setBusy] = createSignal(false);
  const [said, setSaid] = createSignal<string | null>(null);
  const refused = createRefusals<"afresh">();
  const online = createMemo(() => props.link?.link === "online");
  let start: HTMLButtonElement | undefined;

  const begin = async (): Promise<void> => {
    if (!online() || busy()) return;
    setBusy(true);
    setSaid(null);
    refused.say("afresh", null);
    try {
      setSaid(await props.begin());
    } catch (e) {
      refused.say("afresh", typeof e === "string" ? e : String(e));
    } finally {
      setBusy(false);
    }
  };
  /** The question is answered: the focus goes back to where it was asked. */
  const answered = (): void => {
    setAsking(false);
    start?.focus();
  };
  const desc = () => {
    if (busy()) return "He is putting the old one away…";
    if (said() !== null) return said()!;
    if (!online()) return "Once he's connected, he can.";
    return "For a clean start, or when this one has gone astray. What he remembers of you stays.";
  };

  return (
    <Show
      when={asking()}
      fallback={
        <Row title="Start a new conversation" desc={desc()} failed={refused.said("afresh")}>
          <Act ref={start} class="btn btn-secondary" can={online() && !busy()} aria-busy={busy() || undefined} onClick={() => setAsking(true)}>
            Start
          </Act>
        </Row>
      }
    >
      <Confirm
        title="Start a new conversation?"
        desc="What you and he have said at your desk is deleted for good, with his card's last answer and note. What he remembers of you, your reminders and his documents stay. What he said, in his menu, shows his last replies until Fritz is closed."
        keep="Keep this one"
        act="Start anew"
        danger
        onKeep={answered}
        onAct={() => {
          answered();
          void begin();
        }}
      />
    </Show>
  );
}
