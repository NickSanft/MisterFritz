/**
 * Settings › Plex › The cinema's door (plan 29, C21): what the owner does so
 * that friends can come to an evening by a link. Each step is a row: the web
 * server that reads what comes, the name of the links, Windows' firewall, the
 * router, and a try of it all. The door and its state are the shell's
 * (cinema_door.rs); it opens for an evening by itself, and for five minutes
 * from here.
 *
 * Nothing here reaches a router: what is to be forwarded there is said, and
 * done by the owner.
 */
import { createSignal, onMount, Show, type JSX } from "solid-js";
import type { DoorStatus, WebServerStatus } from "../api";
import { Act, createRefusals, Row } from "../layout";
import { Secret } from "../Secret";
import { doorLine, webServerLine } from "../view";
import { Parts, type PartsProps } from "./Parts";

/** How the door stands, and what is asked of the shell: each throws why it
 * wasn't done. */
export interface DoorProps {
  status: DoorStatus | null;
  /** The name of the links, and its key: null leaves the one that is kept. */
  save(name: string, key: string | null): Promise<void>;
  rule(there: boolean): Promise<void>;
  tryIt(on: boolean): Promise<void>;
}

/** Names of this end are ones he can lead here himself. */
export const DUCK = ".duckdns.org";
const free = (name: string): boolean => name.trim().toLowerCase().replace(/[/.]+$/, "").endsWith(DUCK);
const said = (e: unknown): string => (typeof e === "string" ? e : String(e));

export function Door(
  props: DoorProps & {
    server: PartsProps<WebServerStatus>;
    /** Where Discord is to send people back to, and whether it knows that, as
     * his brain has it; null while it hasn't said, or the links have no name. */
    back: { address: string; known: boolean | null } | null;
    open(page: "duckDns" | "discordApplications"): Promise<string | null>;
  },
): JSX.Element {
  const refused = createRefusals<"name" | "page" | "rule" | "try" | "portal">();
  const [naming, setNaming] = createSignal(false);
  /** What is being asked of the shell: Windows may wait long for its answer. */
  const [asking, setAsking] = createSignal<readonly ("rule" | "try")[]>([]);
  const busy = (what: "rule" | "try") => asking().includes(what);
  let change: HTMLButtonElement | undefined;
  const s = () => props.status!;
  const named = () => s().name !== "";
  const keyless = () => free(s().name) && s().key !== "kept";
  const run = async (what: "rule" | "try", asked: () => Promise<void>): Promise<void> => {
    if (busy(what)) return;
    setAsking((all) => [...all, what]);
    refused.say(what, null);
    try {
      await asked();
    } catch (e) {
      refused.say(what, said(e));
    } finally {
      setAsking((all) => all.filter((one) => one !== what));
    }
  };
  const done = (): void => {
    setNaming(false);
    change?.focus();
  };

  /** What there is still to do before it can be tried, as the rows have it. */
  const wants = (): string | null => {
    if (!props.server.status?.here) return "First fetch the web server.";
    if (!named()) return "First give its links a name.";
    if (s().rule === "missing") return "First let callers in through Windows' firewall.";
    if (s().rule === "blocked") return "First take away the rule of Windows that keeps callers out.";
    return null;
  };
  /** An evening has the door to itself: it is only ever begun again. */
  const evening = () => s().evening;
  const stuck = () => s().opened === "failed" || (s().opened === "opening" && s().certificate?.well === false);
  const tryLine = (): string => {
    const at = `https://${s().name}`;
    const first = s().certificate?.well ? "" : " The first time it asks Let's Encrypt for a certificate, by that office's own terms.";
    if (s().trying !== null) {
      return `On a phone with its Wi-Fi off, ${at}/hello says that the door is open. ${at} alone, or with anything else after it, gives nothing at all. It closes by itself after five minutes.`;
    }
    if (evening() && !stuck()) return "It is the evening's for now. On a phone with its Wi-Fi off, the evening's own link shows whether it can be reached.";
    if (evening()) return wants() ?? "Once you have seen to what keeps it shut, have it opened again.";
    return wants() ?? `It opens for five minutes, for a phone with its Wi-Fi off: only from outside does it show that your router forwards the port.${first}`;
  };
  const RULE = {
    missing: "It keeps callers out. Let them in at port 443, to Fritz's desktop app alone and to nothing else. Windows asks you first.",
    there: "It lets callers in at port 443, to Fritz's desktop app alone.",
    blocked: "One of its rules keeps callers from Fritz's desktop app. Open Windows Defender Firewall with Advanced Security, and delete that rule under Inbound Rules.",
  } as const;

  return (
    <Show when={props.status?.wanted}>
      <h3 class="part">The cinema's door</h3>
      <p class="part-desc">
        Those you name come to an evening by its link, at your home's own address. Without that link nobody gets an answer, and with it only those you named come in, once Discord has said who they are.
      </p>
      <div class="panel">
        <Row title={{ shut: "It is shut", opening: "It is opening", open: "It is open", failed: "It isn't open" }[s().opened]} desc={doorLine(s())} alert={s().why} live />
        <Parts
          {...props.server}
          title="What reads what comes in"
          desc={webServerLine(props.server.status)}
          label="Fetch it"
          newer={props.server.status?.newer}
          asks={{
            title: "Remove the web server?",
            desc: "Nobody can come to an evening until it is fetched again. The name and its certificate stay.",
            keep: "Keep it",
          }}
        />
        <Show
          when={naming()}
          fallback={
            <Row
              title="The name of its links"
              desc={
                !named()
                  ? "It has none yet. A free one from Duck DNS will do, or one of your own."
                  : free(s().name)
                    ? `${s().name}. While the door is open, he has it lead to this home. It goes on leading here after that, where nothing answers.`
                    : `${s().name}. It is yours to have lead to this home.`
              }
              alert={
                named() && keyless()
                  ? `${s().name} needs its key, or he can't have it lead here.`
                  : s().led?.well === false
                    ? s().led!.why
                    : null
              }
            >
              <Act ref={change} class={named() ? "btn btn-secondary" : "btn btn-primary"} onClick={() => setNaming(true)}>
                {named() ? "Change it" : "Give it one"}
              </Act>
            </Row>
          }
        >
          <Naming status={s()} save={props.save} done={done} refused={refused} open={props.open} />
        </Show>
        <Show when={props.back}>
          {(back) => (
            <Row
              title="Discord's sign-in"
              desc={
                back().known
                  ? "Discord says who somebody is, and sends them back to this address, which it knows. Public Client has to be on there as well, under OAuth2: whether it is, Discord doesn't say."
                  : `Discord says who somebody is, and sends them back only to an address it was given. On his page in its Developer Portal, under OAuth2, switch Public Client on and add this one to the Redirects.${back().known === null ? " Whether it is there already, Discord didn't say." : ""}`
              }
              failed={refused.said("portal")}
            >
              <div class="row-line under">
                <input type="text" class="field mono" aria-label="The address for Discord" readonly value={back().address} onFocus={(e) => e.currentTarget.select()} />
                <Act class="btn btn-secondary" onClick={() => void props.open("discordApplications").then((why) => refused.say("portal", why))}>
                  Open the portal
                </Act>
              </div>
            </Row>
          )}
        </Show>
        <Row title="Windows' firewall" desc={RULE[s().rule]} failed={refused.said("rule")}>
          <Show when={s().rule !== "blocked"}>
            <Act
              class={s().rule === "missing" ? "btn btn-primary" : "btn btn-secondary"}
              can={!busy("rule")}
              onClick={() => void run("rule", () => props.rule(s().rule === "missing"))}
            >
              {busy("rule") ? "Windows is asking…" : s().rule === "missing" ? "Let them in…" : "Keep them out…"}
            </Act>
          </Show>
        </Row>
        <Row
          title="Your router"
          desc={`This is yours to do, on your router's own page: forward port 443, TCP, to this PC${s().address ? `, which is ${s().address} at home` : ""}. Have the router give this PC the same address each time, too. The links open at home as well where your router leads such a call back in, and some don't. He never asks a router for anything himself.`}
        />
        <Row
          title="Try it from outside"
          desc={tryLine()}
          alert={s().certificate?.well === false ? s().certificate!.why : null}
          failed={refused.said("try")}
        >
          <Show when={!evening() || stuck()}>
            <Act
              class="btn btn-secondary"
              can={!busy("try") && (s().trying !== null || wants() === null)}
              onClick={() => void run("try", () => props.tryIt(s().trying === null))}
            >
              {s().trying !== null ? "Close it" : evening() ? "Open it again" : "Open it"}
            </Act>
          </Show>
        </Row>
      </div>
    </Show>
  );
}

function Naming(props: {
  status: DoorStatus;
  save: DoorProps["save"];
  done(): void;
  refused: { said(what: "name" | "page"): string | null; say(what: "name" | "page", why: string | null): void };
  open(page: "duckDns"): Promise<string | null>;
}): JSX.Element {
  const [name, setName] = createSignal(props.status.name);
  const [key, setKey] = createSignal("");
  const [busy, setBusy] = createSignal(false);
  let field: HTMLInputElement | undefined;
  onMount(() => field?.focus());
  /** The one that is kept stays, where none is given. */
  const keeps = () => props.status.key === "kept";
  const ready = () => !busy() && name().trim() !== "" && (!free(name()) || keeps() || key().trim() !== "");
  const save = async (): Promise<void> => {
    if (!ready()) return;
    setBusy(true);
    props.refused.say("name", null);
    try {
      await props.save(name().trim(), free(name()) ? key().trim() || null : null);
      props.done();
    } catch (e) {
      props.refused.say("name", said(e));
    } finally {
      setBusy(false);
    }
  };
  return (
    <>
      <Row
        title="A free one"
        desc="At Duck DNS, sign in, type a word of your own and press add domain. Choose one that says nothing of you: whoever gives out certificates publishes the names they are for."
        failed={props.refused.said("page")}
      >
        <Act class="btn btn-secondary" onClick={() => void props.open("duckDns").then((why) => props.refused.say("page", why))}>
          Open Duck DNS
        </Act>
      </Row>
      <Row title="The name of its links" desc="The whole of it, with its end.">
        <input
          ref={field}
          type="text"
          class="field google-field"
          placeholder={`something${DUCK}`}
          aria-label="The name of its links"
          maxLength={253}
          value={name()}
          spellcheck={false}
          autocomplete="off"
          onInput={(e) => setName(e.currentTarget.value)}
          onKeyDown={(e) => {
            if (e.key !== "Enter") return;
            e.preventDefault();
            void save();
          }}
        />
      </Row>
      <Show when={free(name())}>
        <Row title="Its key" desc="Duck DNS calls it your token, at the top of its page. With it he has the name lead here. It is kept sealed on this PC, and told to nobody but Duck DNS.">
          <Secret class="google-field" label="Your Duck DNS key" value={key()} set={setKey} enter={() => void save()} placeholder={keeps() ? "Kept" : "Your token"} maxLength={64} />
        </Row>
      </Show>
      <Row title="Keep it" desc={free(name()) || name().trim() === "" ? "He tells Duck DNS at once, so you hear whether the key is right." : "Have that name lead to your home's address yourself."} failed={props.refused.said("name")}>
        <div class="row-line">
          <Act class="btn btn-secondary" onClick={() => props.done()}>
            Cancel
          </Act>
          <Act class="btn btn-primary" can={ready()} aria-busy={busy() || undefined} onClick={() => void save()}>
            Save
          </Act>
        </div>
      </Row>
    </>
  );
}
