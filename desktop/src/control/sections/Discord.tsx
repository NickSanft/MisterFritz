/**
 * The first run's third step, for a brain Fritz runs (plan 19, I4): a bot of
 * his own on Discord, if the owner wants one. The token pasted here goes to
 * the shell to be checked with Discord, and stays in its field until it is
 * kept, as the shell asks again only about the one it is given. Kept, it is
 * sealed on this PC and the field is cleared; nothing shows it again.
 *
 * Whoever the owner says they are there is his owner from then on, and what
 * he learned of them at this desk goes to that account. So a number typed by
 * hand is asked about once more, and what he learned goes along only once.
 */
import { createEffect, createSignal, For, on as whenever, onMount, Show, Switch, Match, type JSX } from "solid-js";
import { Act, Confirm, createRefusals, Row } from "../layout";
import type { Bot, Failed } from "../setup";
import type { SetupStore } from "../setupStore";
import { INTENT_OFF, isDiscordId, learnedLine, ownerLine } from "../setupView";
import { HowHeStands, type BrainProps } from "./Brain";

const STEPS = [
  "Press New Application, and give it the name he should have there.",
  "Under Bot, turn on Message Content Intent, and save.",
  "There too, press Reset Token, and copy what it shows.",
];

export function Discord(props: { setup: SetupStore; brain: BrainProps }): JSX.Element {
  const { setup } = props;
  const [token, setToken] = createSignal("");
  const [busy, setBusy] = createSignal(false);
  /** Discord is asked about the token in the field. */
  const [asking, setAsking] = createSignal(false);
  /** The bot of the token in the field, once Discord knew it. */
  const [bot, setBot] = createSignal<Bot | null>(null);
  const [failed, setFailed] = createSignal<Failed | null>(null);
  /** Why something else came to nothing. */
  const refused = createRefusals<"discordApplications" | "discordInvite" | "keep" | "forget">();
  /** Another token is wanted than the one he has. */
  const [another, setAnother] = createSignal(false);
  /** The owner isn't who Discord says the bot's is. */
  const [notThem, setNotThem] = createSignal(false);
  /** Asking whether to forget his bot's token (plan 22, R8). */
  const [forgetting, setForgetting] = createSignal(false);
  let forgetButton: HTMLButtonElement | undefined;
  const [id, setId] = createSignal("");
  /** The number typed, to be looked at once more. */
  const [sure, setSure] = createSignal(false);

  const status = () => setup.status();
  const has = () => status()?.token === "yes" && !another();
  // Asked of the bot he had: with a bot or none since, it isn't asked.
  createEffect(whenever(has, () => setForgetting(false), { defer: true }));
  const his = () => status()?.bot ?? null;
  let tokenField: HTMLInputElement | undefined;
  let idField: HTMLInputElement | undefined;
  let answer: HTMLDivElement | undefined;
  let kept: HTMLDivElement | undefined;

  /** One thing at a time, what Discord last said forgotten. */
  const during = async (act: () => Promise<void>): Promise<void> => {
    if (busy()) return;
    setBusy(true);
    setFailed(null);
    try {
      await act();
    } finally {
      setBusy(false);
    }
  };
  /** The focus on the first thing to press in `at`: what had it has gone. */
  const on = (at: HTMLElement | undefined) => at?.querySelector<HTMLElement>("button, input")?.focus();

  /** What is asked of the owner about the bot just checked. */
  const question = () => {
    const b = bot();
    if (!b) return "";
    if (!b.messageContent) return `${b.bot} can't connect yet`;
    if (sure()) return `Are you ${id().trim()}?`;
    return b.owner && !notThem() ? `${b.bot} is ${b.owner.name}'s. Is that you?` : "Your number on Discord";
  };

  const anew = (): void => {
    setBot(null);
    setFailed(null);
    setNotThem(false);
    setSure(false);
  };
  /** The token Check was pressed for while Discord was asked about another. */
  let next: string | null = null;
  const check = async (): Promise<void> => {
    if (token().trim() === "") return;
    if (asking()) {
      next = token();
      return;
    }
    next = null;
    const given = token();
    await during(async () => {
      setAsking(true);
      const said = await setup.check(given);
      setAsking(false);
      // Another was typed meanwhile: that answer is no news of it.
      if (given !== token()) return;
      anew();
      if ("failed" in said) {
        setFailed(said.failed);
        tokenField?.focus();
        return;
      }
      setBot(said.bot);
      on(answer);
    });
    if (next !== given && next === token()) await check();
  };
  /** Whose the bot he has is, and whether it can connect still. */
  const ask = () =>
    during(async () => {
      const said = await setup.check(null);
      if ("failed" in said) setFailed(said.failed);
      await setup.read();
    });
  const keep = (owner: string | null) =>
    during(async () => {
      refused.say("keep", null);
      const why = await setup.keep(owner);
      refused.say("keep", why);
      if (why) return;
      setToken("");
      setId("");
      setAnother(false);
      anew();
      on(kept);
    });
  const forget = () =>
    during(async () => {
      refused.say("forget", null);
      const no = await setup.forget();
      refused.say("forget", no);
      // Forgotten, the token is asked for; not, the focus stays on Forget.
      if (!no) tokenField?.focus();
    });
  const open = async (page: "discordApplications" | "discordInvite"): Promise<void> => {
    refused.say(page, null);
    refused.say(page, await setup.open(page));
  };

  onMount(() => void setup.read().then(() => (has() && !his() ? ask() : undefined)));

  /** Back to the bot he has: the shell speaks of the one checked last, so
   * of his again before he is invited anywhere. */
  const leave = (): void => {
    if (busy()) return;
    setToken("");
    setAnother(false);
    anew();
    void ask();
    on(kept);
  };

  const enter = (act: () => unknown) => (e: KeyboardEvent) => {
    if (e.key !== "Enter") return;
    e.preventDefault();
    void act();
  };
  const goOn = (): void => {
    if (!isDiscordId(id().trim())) return;
    // Another number: what was said of the last isn't of it.
    refused.say("keep", null);
    setSure(true);
    on(answer);
  };

  return (
    <Show when={status() || setup.unread()}>
    <Show
      when={has()}
      fallback={
        <>
          <div class="panel">
            <Row title="Discord's developer page" desc="It opens in your browser, where you sign in. Any Discord account will do." alert={bot() ? null : setup.unread()} failed={refused.said("discordApplications")}>
              <Act class="btn btn-secondary" onClick={() => void open("discordApplications")}>
                Open
              </Act>
            </Row>
            <ol class="to-do" aria-label="What to do there">
              <For each={STEPS}>{(s) => <li>{s}</li>}</For>
            </ol>
            <Row
              title="His bot's token"
              desc={asking() ? "Asking Discord about it…" : "Paste it here: Fritz checks it with Discord, then seals it on this PC. It isn't shown again."}
              alert={
                failed()?.say ??
                (status()?.token === "unreadable" && !bot() ? "Windows can't open the one he had, so it has to be pasted again." : null)
              }
            >
              <div class="row-line">
                <input
                  ref={tokenField}
                  type="password"
                  class="field mono bot-token"
                  value={token()}
                  placeholder="Paste the token"
                  aria-label="His bot's token"
                  spellcheck={false}
                  autocomplete="off"
                  onInput={(e) => {
                    setToken(e.currentTarget.value);
                    anew();
                  }}
                  onKeyDown={enter(check)}
                />
                <Act
                  class="btn btn-secondary"
                  can={token().trim() !== ""}
                  aria-busy={busy() || undefined}
                  onClick={() => void check()}
                >
                  Check
                </Act>
              </div>
            </Row>
            <Show when={another()}>
              <Row title="Or leave it as it is" desc="He keeps the bot he has.">
                <Act class="btn btn-ghost" can={!busy()} onClick={leave}>
                  Keep his bot
                </Act>
              </Row>
            </Show>
          </div>
          <div ref={answer} role="group" aria-label={question() || undefined}>
            <Show when={bot()}>
              {(b) => (
                <div class="panel">
                  <Switch>
                    <Match when={!b().messageContent}>
                      <Row title={question()} alert={INTENT_OFF}>
                        <Act class="btn btn-primary" aria-busy={busy() || undefined} onClick={() => void check()}>
                          Check again
                        </Act>
                      </Row>
                    </Match>
                    <Match when={b().owner && !notThem()}>
                      <Row
                        title={question()}
                        desc={[
                          "Then he knows you there and at this desk as one person, and does for you what he does only for his owner.",
                          status()?.owner ? learnedLine(status()!.owner, b().owner!.id) : "",
                        ].join(" ")}
                        failed={refused.said("keep")}
                      >
                        <div class="row-line">
                          <Act
                            class="btn btn-secondary"
                            onClick={() => {
                              setNotThem(true);
                              idField?.focus();
                            }}
                          >
                            No
                          </Act>
                          <Act class="btn btn-primary" aria-busy={busy() || undefined} onClick={() => void keep(null)}>
                            Yes, that's me
                          </Act>
                        </div>
                      </Row>
                    </Match>
                    <Match when={sure()}>
                      <Row
                        title={question()}
                        desc={`Look once more: whoever has this number is his owner from now on. ${learnedLine(status()?.owner ?? null, id().trim())}`}
                        failed={refused.said("keep")}
                      >
                        <div class="row-line">
                          <Act
                            class="btn btn-secondary"
                            onClick={() => {
                              setSure(false);
                              idField?.focus();
                            }}
                          >
                            Change it
                          </Act>
                          <Act class="btn btn-primary" aria-busy={busy() || undefined} onClick={() => void keep(id().trim())}>
                            Yes, that's me
                          </Act>
                        </div>
                      </Row>
                    </Match>
                    <Match when={true}>
                      <Row
                        title={question()}
                        desc="15 to 20 digits, not your name: in Discord's settings, under Advanced, turn on Developer Mode. Then right-click your name and press Copy User ID."
                      >
                        <div class="row-line">
                          <input
                            ref={idField}
                            type="text"
                            inputmode="numeric"
                            class="field mono bot-owner"
                            value={id()}
                            placeholder="15 to 20 digits"
                            aria-label="Your number on Discord"
                            spellcheck={false}
                            autocomplete="off"
                            onInput={(e) => setId(e.currentTarget.value)}
                            onKeyDown={enter(goOn)}
                          />
                          <Act class="btn btn-primary" can={isDiscordId(id().trim())} onClick={goOn}>
                            Go on
                          </Act>
                        </div>
                      </Row>
                    </Match>
                  </Switch>
                </div>
              )}
            </Show>
          </div>
        </>
      }
    >
      <div class="panel" ref={kept}>
        <Row
          title="Add him to a server"
          desc={
            his()
              ? "Discord asks you which. He answers there when he's mentioned, and in a private message."
              : "Once Discord has said which bot is his. He answers there when he's mentioned, and in a private message."
          }
          failed={refused.said("discordInvite")}
        >
          <Act
            class="btn btn-primary"
            can={his() !== null && !busy()}
            onClick={() => void open("discordInvite")}
          >
            Invite him
          </Act>
        </Row>
        {/* Once nothing worse is said of his bot. */}
        <Show when={his()?.messageContent && his()!.public && !failed()}>
          <Row
            title="Anyone can add him to a server"
            desc="And use him there, on this PC. To keep that to yourself, turn off Public Bot on Discord's page: it's under Bot. You can still add him."
            failed={refused.said("discordApplications")}
          >
            <div class="row-line">
              <Act class="btn btn-secondary" onClick={() => void open("discordApplications")}>
                Open
              </Act>
              <Act
                class="btn btn-secondary"
                aria-busy={busy() || undefined}
                // Off, the row goes, and takes the focus with it.
                onClick={() => void ask().then(() => (failed() || !his()?.public) && on(kept))}
              >
                Check again
              </Act>
            </div>
          </Row>
        </Show>
        <Row
          title={his() ? `${his()!.bot} is his bot` : "He has a bot on Discord"}
          desc={
            busy() && !his()
              ? "Asking Discord which…"
              : "Its token is sealed on this PC."
          }
          alert={failed()?.say ?? (his() && !his()!.messageContent ? INTENT_OFF : null)}
        >
          <div class="row-line">
            <Show when={failed() || !his()?.messageContent}>
              <Act
                class="btn btn-secondary"
                aria-busy={busy() || undefined}
                // All well, it goes, and takes the focus with it.
                onClick={() => void ask().then(() => his()?.messageContent && on(kept))}
              >
                Check again
              </Act>
            </Show>
            <Act
              class="btn btn-secondary"
              can={!busy()}
              onClick={() => {
                setAnother(true);
                setFailed(null);
                tokenField?.focus();
              }}
            >
              Use another
            </Act>
          </div>
        </Row>
        <Show
          when={forgetting()}
          fallback={
            <Row title="Forget his bot" desc="He leaves Discord. Its token still works elsewhere, until you press Reset Token on Discord's page." failed={refused.said("forget")}>
              <Act
                ref={forgetButton}
                class="btn btn-danger"
                can={!busy()}
                onClick={() => setForgetting(true)}
              >
                Forget it
              </Act>
            </Row>
          }
        >
          <Confirm
            title={`Forget ${his()?.bot ?? "his bot"}?`}
            desc="He leaves Discord at once, and its token is taken off this PC. To have him back, you paste a token again. Until you press Reset Token on Discord's page, this one still works elsewhere."
            keep="Keep it"
            act="Forget it"
            danger
            onKeep={() => {
              setForgetting(false);
              forgetButton?.focus();
            }}
            onAct={() => {
              setForgetting(false);
              forgetButton?.focus();
              void forget();
            }}
          />
        </Show>
        <Row title="His owner there" desc={ownerLine(status()?.owner ?? null, his())} />
        {/* Started again with his token, he may say here that he can't sign in. */}
        <HowHeStands {...props.brain} />
      </div>
    </Show>
    </Show>
  );
}
