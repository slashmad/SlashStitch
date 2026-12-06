const LATEST_RELEASE_API = "https://api.github.com/repos/slashmad/SlashStitch/releases/latest";
const VERSION = /^v?(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)(-[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?(?:\+[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?$/;

/** Return the tag of a newer stable release, if the background check succeeds. */
export async function checkForAppUpdate(
  installedVersion: string,
  fetcher: (url: string, options: RequestInit) => Promise<Response>,
): Promise<string | null> {
  const installed = VERSION.exec(installedVersion);
  if (!installed) return null;

  try {
    const response = await fetcher(LATEST_RELEASE_API, {
      headers: { Accept: "application/vnd.github+json" },
      credentials: "omit",
      redirect: "error",
      signal: AbortSignal.timeout(8_000),
    });
    if (!response.ok) return null;

    const release = await response.json() as { tag_name?: unknown; draft?: boolean; prerelease?: boolean } | null;
    if (typeof release?.tag_name !== "string" || release.draft || release.prerelease) return null;
    const latest = VERSION.exec(release.tag_name);
    if (!latest || latest[4]) return null;

    for (const part of [1, 2, 3]) {
      const difference = BigInt(latest[part]) - BigInt(installed[part]);
      if (difference !== 0n) return difference > 0n ? release.tag_name : null;
    }

    return installed[4] ? release.tag_name : null;
  } catch {
    return null;
  }
}
