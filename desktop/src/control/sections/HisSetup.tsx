/**
 * What the first run set up for the brain Fritz runs (plan 19, I5), to
 * change at any time: his models, in Settings › Brain, his bot, in Discord,
 * and the section only that brain has (plan 22, R29), Documents & data. His
 * models and his bot are opened by their rows, as each looks around when it
 * shows: for Ollama, or with Discord. His settings file, his documents and
 * his panel are the owner's to look into.
 */
import { createEffect, createMemo, createSignal, on, Show, type JSX } from "solid-js";
import { Toggle } from "../../divora/components/Toggle";
import type { BrainHost } from "../api";
import { createChoosing } from "../choosing";
import { Act, Advanced, createRefusals, Row, Section } from "../layout";
import type { SetupStatus } from "../setup";
import type { SetupStore } from "../setupStore";
import { discordLine, modelsLine } from "../setupView";
import type { BrainProps } from "./Brain";
import { Banner, type BannerProps } from "./Banner";
import { BringOver } from "./BringOver";
import { Discord } from "./Discord";
import { Models } from "./Models";

/** Reads how he is set up for the sections that show it: once Fritz runs
 * him, and again once he has started with what was brought over, which is in
 * its place then, and his. `host` is null while they don't show. */
export function readsHim(setup: SetupStore, host: () => BrainHost | null): void {
  const runsHere = createMemo(() => host()?.available === true && host()!.hosted);
  createEffect(() => {
    if (!runsHere()) return;
    void setup.read();
    void setup.readBring();
  });
  const up = createMemo(() => host()?.state === "running");
  createEffect(on(up, (is) => void (is && runsHere() && setup.bring()?.brought && setup.read())));
}

/** A row that says how a part of him is set up, and opens what changes it. */
function Opens(props: {
  setup: SetupStore;
  title: string;
  desc(status: SetupStatus): string;
  /** The button's name to a screen reader. */
  label: string;
  open: boolean;
  set(open: boolean): void;
}): JSX.Element {
  return (
    <Show when={props.setup.status()} fallback={<Row title={props.title} desc="Looking…" alert={props.setup.unread()} />}>
      {(status) => (
        <Row title={props.title} desc={props.desc(status())}>
          <Act
            class="btn btn-secondary"
            aria-expanded={props.open}
            aria-label={props.label}
            onClick={() => props.set(!props.open)}
          >
            {props.open ? "Done" : "Change"}
          </Act>
        </Row>
      )}
    </Show>
  );
}

/** Under Settings › Brain's own rows: what he thinks with. */
export function HisModels(props: { setup: SetupStore }): JSX.Element {
  const [open, setOpen] = createSignal(false);
  return (
    <>
      <div class="panel">
        <Opens
          setup={props.setup}
          title="His models"
          desc={(s) => modelsLine(s, props.setup.models(), props.setup.ollama())}
          label="Change his models"
          open={open()}
          set={setOpen}
        />
      </div>
      <Show when={open()}>
        <Models setup={props.setup} />
      </Show>
    </>
  );
}

/** Settings › Discord: his bot there, and his banner. */
export function HisDiscord(props: {
  /** Fritz runs his brain. One of the owner's own has its bot in its .env. */
  here: boolean;
  setup: SetupStore;
  brain: BrainProps;
  banner: BannerProps["ask"];
}): JSX.Element {
  const [open, setOpen] = createSignal(false);
  return (
    <Section
      id="discord"
      line="Where else he answers"
      desc={
        props.here
          ? "With a bot of his own he answers on Discord too. Without one he is on your desktop alone, and can still remind you of things there."
          : "He answers there too if his brain has a bot's token (DISCORD_BOT_TOKEN, in its .env file)."
      }
      more={
        <Show when={props.here && open()}>
          <Discord setup={props.setup} brain={props.brain} />
        </Show>
      }
    >
      <Show when={props.here}>
        <Opens setup={props.setup} title="His bot" desc={discordLine} label="Change how he is on Discord" open={open()} set={setOpen} />
      </Show>
      <Show when={!props.here || props.setup.status()?.token === "yes"}>
        <Banner link={props.brain.link} ask={props.banner} />
      </Show>
    </Section>
  );
}

/** Settings › Documents & data. */
export function HisData(props: {
  setup: SetupStore;
  host: BrainHost | null;
  /** Open the folder he looks for documents in. */
  openDocuments(): void;
}): JSX.Element {
  const { choose, refused: unkept, Restarting } = createChoosing(props);
  /** He is running: his panel is only there then. */
  const up = () => props.host?.state === "running";
  /** Why his file, his panel or the web chat didn't open. */
  const refused = createRefusals<"file" | "panel" | "chat">();
  const OPENS = { file: "openSettings", panel: "openPanel", chat: "openChat" } as const;
  const open = async (what: "file" | "panel" | "chat"): Promise<void> => {
    refused.say(what, null);
    refused.say(what, await props.setup[OPENS[what]]());
  };
  return (
    <Section
      id="data"
      line="What he reads, and what he keeps"
      desc="All of it is kept on this PC."
      more={
        <>
          <h3 class="part">If you ran him yourself before</h3>
          <BringOver setup={props.setup} />
        </>
      }
    >
      <Row title="His documents" desc="What you put in this folder, he reads, and can find again when you ask: Word, PDF, Excel, CSV and plain text (.docx, .pdf, .xlsx, .csv, .txt, .md)." act="documents">
        <Act class="btn btn-secondary" aria-label="Open his documents" onClick={() => props.openDocuments()}>
          Open
        </Act>
      </Row>
      <Show when={props.setup.status()?.choices}>
        {(his) => (
          <>
            <Row
              title="Others may ask about them"
              desc="Off, he looks in his documents for you alone. On, whoever can talk to him may be told what is in them, on Discord too."
              failed={unkept.said("documents")}
            >
              <Toggle
                ariaLabel="Others may ask about them"
                on={his().documents}
                onChange={(documents) => void choose("documents", { documents })}
              />
            </Row>
            <Row
              title="The web chat"
              desc={
                his().chat
                  ? "Talk to him in your browser, on this PC. It asks for a password: Fritz copies it, so paste it there. Give the same name each time: he knows you there by it."
                  : "Off. On, you can talk to him in your browser, on this PC, behind a password Fritz makes."
              }
              failed={unkept.said("chat") ?? refused.said("chat")}
            >
              <div class="row-line">
                <Show when={his().chat}>
                  <Act class="btn btn-secondary" aria-label="Open the web chat" can={up()} onClick={() => void open("chat")}>
                    Open
                  </Act>
                </Show>
                <Toggle
                  ariaLabel="The web chat"
                  on={his().chat}
                  onChange={(chat) => {
                    refused.say("chat", null);
                    void choose("chat", { chat });
                  }}
                />
              </div>
            </Row>
          </>
        )}
      </Show>
      <Restarting />
      <Row
        title="His panel"
        desc={
          up()
            ? "His documents, his schedules and the people he knows, each of whom he can be made to forget there, in your browser. It asks for a password: Fritz copies it, so paste it there. Any name will do."
            : "Once his brain is running: his documents, his schedules and the people he knows, each of whom he can be made to forget there, in your browser."
        }
        failed={refused.said("panel")}
      >
        <Act
          class="btn btn-secondary"
          aria-label="Open his panel"
          can={up()}
          onClick={() => void open("panel")}
        >
          Open
        </Act>
      </Row>
      <Advanced id="data">
        <Row
          title="His settings file"
          desc="His brain's .env: everything else, by the names in the README. Save it, then press Restart in Settings › Brain: he reads it as he starts."
          failed={refused.said("file")}
        >
          <Act class="btn btn-secondary" aria-label="Open his settings file" onClick={() => void open("file")}>
            Open
          </Act>
        </Row>
      </Advanced>
    </Section>
  );
}
