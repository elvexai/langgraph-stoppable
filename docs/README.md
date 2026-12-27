# The docs site

Made with [Docusaurus](https://docusaurus.io). You need the current LTS of Node.js and [uv](https://docs.astral.sh/uv/).

```bash
npm ci --ignore-scripts --prefix ../js     # the TypeScript reference needs the types that the package uses
npm ci --ignore-scripts
npm start                                  # opens http://localhost:3000 and reloads when you save
```

| | |
|---|---|
| `content/` | The pages |
| `examples/` | The code on the pages. The tests of both packages run it, so change it here and not in a page |
| `content/reference/` | Written by `npm start` and `npm run build` from the doc comments in the source. Git ignores it |
| `versioned_docs/`, `versioned_sidebars/`, `versions.json` | The docs of each release, once there is one. Written by `npm run new-version` |
| `released.ts` | Which versions there are, and where they are on the site |
| `markdown.ts` | Makes a Markdown version of every page, and `llms.txt`, for agents |
| `design.md` | Why the packages are built the way they are. Not on the site |
| `src/api.json` | Where the names in code link to, for each language |

`npm run build` fails on a broken link, and `npm start` doesn't. `npm run check-links` also checks the links to LangChain's reference, and
needs a build and the internet. Search only works in a build: `npm run build && npm run serve`.

The `overrides` in `package.json` are fixed versions of packages that Docusaurus and its plugins still pin to vulnerable ones. Remove one when
`npm audit` stays quiet without it.

In a page, `<Py>` and `<Ts>` show text for one language, and `<Api name="Stop" />` links a name to the reference of the chosen language.

## Versions

People who open the site see the docs of the newest release. What is on `main` is at `/next`, with a note that it isn't released. Before the
first release there is only `main`, and a line at the top of the site says so.

With each release, freeze the pages:

```bash
npm run new-version 0.1
```

There is one version of the docs for each minor version, such as `0.1`, for both packages. For a pre-release or a patch, such as `0.1.1`, run
it with `0.1` again, which replaces that version. Commit what it writes.

The frozen pages have their code and links written into them, so a change in `examples/` or in the source doesn't reach them. To fix a mistake
in a released version, change its page in `versioned_docs/` too. Pictures in `static/` are shared by all versions.

## Publishing

[`docs.yml`](../.github/workflows/docs.yml) puts the site on GitHub Pages. It only runs when you start it, so nothing is public until then.
Turn Pages on once, which needs admin rights:

```bash
gh api -X POST repos/{owner}/{repo}/pages -f build_type=workflow
gh workflow run docs.yml
```

To publish on every merge, add `push: {branches: [main]}` to its triggers. The address and the GitHub links come from the repository.
