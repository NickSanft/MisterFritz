/**
 * What Settings › Model can have him do: the poses of plan 18's checkpoint
 * C4, each of which bends what is hard to make, so a crease or a tear in his
 * clothes shows, and which he never takes on the desktop; and his own
 * animations, which he does there (src/avatar/acts.ts).
 */
import type { ActName } from "../avatar/acts";
import type { Pose } from "../avatar/VrmActor";

type Turn = readonly [x: number, y: number, z: number];
type Bone = keyof Pose;

/** The same on both sides of him: `turn` is his left's. */
function both(bone: string, [x, y, z]: Turn): Pose {
  return { [`left${bone}` as Bone]: [x, y, z], [`right${bone}` as Bone]: [x, -y, -z] };
}

const FINGERS = ["Index", "Middle", "Ring", "Little"];
const FISTS: Pose = Object.assign(
  {},
  ...FINGERS.flatMap((f) => [
    both(`${f}Proximal`, [0, 0, -1.35]), both(`${f}Intermediate`, [0, 0, -1.6]), both(`${f}Distal`, [0, 0, -1]),
  ]),
  both("ThumbMetacarpal", [0.3, 0.25, 0]), both("ThumbProximal", [0, 0.6, 0]), both("ThumbDistal", [0, 0.8, 0]),
);

export interface NamedPose {
  id: string;
  label: string;
  /** null: standing. */
  pose: Pose | null;
  /** The room it takes, as a share of his height, if he takes more. */
  tall?: number;
  /** What he does over it, again and again. */
  act?: ActName;
}

export const POSES: readonly NamedPose[] = [
  { id: "stand", label: "Standing", pose: null },
  { id: "out", label: "Arms out", pose: { ...both("UpperArm", [0, 0, 0]), ...both("LowerArm", [0, 0, 0]) } },
  { id: "up", label: "Arms up", pose: { ...both("UpperArm", [0, 0, 1.1]), ...both("LowerArm", [0, 0, 0.2]) }, tall: 1.25 },
  {
    id: "bent",
    label: "Bent over",
    pose: {
      hips: [0.45, 0, 0],
      spine: [0.35, 0, 0],
      neck: [0.1, 0, 0],
      ...both("UpperLeg", [-0.45, 0, 0]),
      rightUpperArm: [-0.35, 0.95, 1.35],
      rightLowerArm: [0, 1.6, 0],
    },
  },
  {
    id: "stride",
    label: "Stride",
    pose: {
      leftUpperLeg: [-0.5, 0, 0],
      leftLowerLeg: [0.15, 0, 0],
      rightUpperLeg: [0.45, 0, 0],
      rightLowerLeg: [0.35, 0, 0],
      leftUpperArm: [0.35, 0, -1.45],
      rightUpperArm: [-0.35, 0, 1.45],
    },
  },
  {
    id: "fists",
    label: "Fists",
    pose: { ...both("UpperArm", [-0.2, 0, -1.3]), ...both("LowerArm", [0, -1.7, 0]), ...FISTS },
  },
];

const LABELS: Readonly<Record<ActName, string>> = { bow: "Bow", listen: "Listen", read: "Read", write: "Write", watch: "Check the time", conjure: "Conjure", snap: "Snap his fingers" };

/** His animations, each from where he stands. */
export const DOES: readonly NamedPose[] = (Object.keys(LABELS) as ActName[]).map((act) => ({ id: act, label: LABELS[act], pose: null, act }));
