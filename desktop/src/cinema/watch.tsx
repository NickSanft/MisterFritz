/** The cinema's page begins (cinema/page.py has its HTML): the evening's
 * link, whose first part is its word, is all it knows and all it asks. */
import { render } from "solid-js/web";
import "./look.css";
import { Line } from "./inStep";
import { Page } from "./Page";
import { Projector } from "./projector";

const evening = `${location.origin}/${location.pathname.split("/")[1]}/`;
const root = document.getElementById("root")!;

render(
  () => (
    <Page
      title={root.dataset.title ?? ""}
      poster={root.dataset.poster}
      kit={{
        line: (clock, hears) => new Line(`${evening.replace(/^http/, "ws")}clock`, clock, hears),
        film: (video, where, hears) => new Projector(video, `${evening}film/master.m3u8`, where, hears),
        async known() {
          try {
            const { status } = await fetch(`${evening}site/watch.js`, { method: "HEAD", cache: "no-store" });
            return status === 200 || (status === 403 ? false : null);
          } catch {
            return null;
          }
        },
        anew: () => location.assign(evening),
      }}
    />
  ),
  root,
);
