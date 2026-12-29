# better-custom

Manage custom providers and edit models in bulk in Pi and Oh My Pi (OMP).

## Compatibility

Supports Pi and OMP 19.x from the same entry point. The extension uses the
running host's keyboard and text-rendering helpers. Pi keeps its JSON config.
OMP uses its own agent directory and preserves the existing config format.
Neither host needs the other host's packages installed.

## Install

From npm:

```bash
pi install npm:better-custom
```

From GitHub:

```bash
pi install https://github.com/ratatulieoi/better-custom
```

## Usage

Open the manager with `/better-custom`. Type a provider name or model ID to
search across providers. For example, `/better-custom coder` starts with `coder`
in the search field. Exact matches appear before fuzzy matches.

Press **Enter** on a provider to see its models or on a model to edit it.
Press **Tab** to rename or delete the provider, discover new models, or set a
context window for all its models. Returning to a list restores your search,
cursor and marks.

### Keyboard shortcuts

| Key | Action in a list |
| --- | --- |
| `↑` / `↓` | Move one row, wrapping at the ends |
| `PgUp` / `PgDn` | Move one page |
| `Home` / `End` | Jump to the first or last match |
| `Enter` / `→` | Open or confirm. No matches? Stay in the list. |
| `Esc` / `←` | Go back one screen or close the manager at the provider list |
| `Backspace` / `Ctrl+U` | Remove the last search character or clear the search |
| `Tab` | Open provider actions |
| `Ctrl+N` | Add a provider from the main list, or add model IDs inside a provider |
| `F5` | Discover new models from the model list or provider actions |
| `Space` | Mark or unmark one model |
| `Ctrl+A` | Toggle all matching models, including matches off screen |
| `Ctrl+X` | Clear all marks, including hidden ones |
| `?` | Show or hide shortcuts for the current screen |

### Edit several models

1. Open a provider and type part of a model ID, such as `coder`.
2. Press **Ctrl+A** to mark the matches. Use **Space** to adjust the selection.
3. Press **Enter**. Choose a field, enter its new value and confirm the change.

Changing the search keeps previously marked models. **Enter** edits all marked
models, even those hidden by the current search. With no marks, it edits only
the highlighted model. Deletion always requires confirmation.

You can change reasoning, vision, context window, max output tokens, endpoint
overrides and HTTP headers. Each edit changes one field. Use `0` to clear a token
limit or `-` to clear an endpoint override or headers. A headers edit replaces
the entire headers object for each selected model.

### Add a provider

Press **Ctrl+N** in the provider list. Choose a style, enter the endpoint and
choose a unique name. Enter an API key or select **No API key**. To go back
without starting over, press **Esc**. Changing the endpoint clears the key and
model selection so credentials don't go to a different server. Changing the key
or authentication mode also clears draft profiles and model selections.

**Discover from /models** lists IDs without sending a prompt. It works with
OpenAI Chat and Responses, Claude Messages, Gemini native and Ollama. Mark
models with **Space** or **Ctrl+A**, then press **Enter**. **Esc** cancels.
If discovery fails or takes more than 15 seconds, retry or enter IDs manually,
one per line or separated by commas.

- **Add with current defaults** enables images and reasoning up to `xhigh`.
- **Review API matches** suggests a route per model. New models start with
  text input and reasoning off unless the list explicitly reports images or
  reasoning (up to `high`). For existing models, use **Match API & endpoint**
  in the editor. This changes only routing, not capabilities or other settings.

Open a row to exclude it or choose an API manually. **Test selected** is
optional. After confirmation it sends a short prompt (up to 64 output tokens
per request). Requests may cost money. A successful test verifies only that
prompt, not an entire host session, tools, vision or reasoning. For a custom
Messages server, OMP uses Bearer authentication while Pi uses `x-api-key`.
Cross-origin overrides and custom authentication require manual review.

Testing never saves. Confirm **Apply selected** to write the selected routes,
then open `/model` to reselect a model.

### Metadata headers

Use **Headers…** on the add-provider model step and in **Review API matches**
(for selected rows or an individual row) to select request metadata
profiles for discovery, inference and minimal tests.

- **Modes:** **Auto Match** tries the current headers first, then approved
  metadata profiles that apply to the operation. Choose **Default** or a named
  profile to lock it. Adding another profile keeps the lock. The menu shows
  the effective GET and POST modes separately. A successful **Both** profile
  is suggested first for POST, but discovery does not verify inference.
- **Review:** Shared changes skip excluded rows and individual overrides.
  Choose **Use shared profiles** on a row to rejoin shared changes. A conflicting
  locked profile skips that model; choose another profile on the row to retry.
- **Profiles:** You can keep at most 3 profiles per scope including **Default**: Default
  plus up to two named profiles. Add one from the `X-Project-Id` or
  `X-Client-Name` preset, or enter custom safe JSON.
- **Scope:** Each named profile applies to **Discovery only**, **Inference
  only** or **Both**. Removing inference metadata in review preserves discovery settings.
- **Safe metadata only:** Only literal, non-secret string metadata is accepted,
  and values are saved as plain text on Apply. Do not put API keys, tokens,
  cookies, credentials or other secrets in a profile; secret-like or invalid
  headers are rejected.
- **Request limits:** Discovery uses at most 6 GET requests. Minimal testing
  uses at most 8 POST requests per tested model.

On observed Pi 0.80.7 and OMP 19.8.15, all four APIs forwarded nonconflicting
provider and model metadata. Conflicting headers are blocked for all APIs
because Gemini collisions are not reliably overridden; they are never
overwritten or guessed.

### API keys for discovery and testing

The add flow sends a typed key literally and stores it in plain text. For
existing providers, the re-probe command reads the stored key as follows:

- **Pi:** `$DEMO_KEY` reads the environment variable. A bare `DEMO_KEY` is literal.
- **OMP:** Use `DEMO_KEY` without a dollar sign. OMP checks the exact stored name
  in the environment and falls back to the literal string. If only `DEMO_KEY` is
  set, `$DEMO_KEY` stays literal. The manager warns you without rewriting the file.
- **Both:** `!command` uses the command's output. The `dummy` and `ollama`
  placeholders omit the key during discovery and testing.

## Reasoning settings

In `/better-custom`, select one or more models and choose **Reasoning**.

- To set the highest level, choose `minimal`, `low`, `medium`, `high`, `xhigh` or
  `max`. Older Pi versions stop at `xhigh`. Choose **Off** to disable reasoning.
- To enable one level without changing the others, choose **Add or map a level**.
  Select the level and enter the value your provider accepts. Leave the field
  blank to use the default. If the selected models have different mappings,
  a blank keeps each model's mapping.

For example, mapping `xhigh` to `max` sends `max` when you select `xhigh`. To
get a separate `max` option, enable `max` itself. Pi stores these settings in
`thinkingLevelMap`. OMP uses `thinking.efforts` and `thinking.effortMap`.

## Configuration

The extension uses the host-provided agent directory instead of hard-coding
`~/.pi/agent`. Existing `models.yml`, `models.yaml`, or `models.json` files are
kept in their current format. A fresh OMP config is created as `models.yml`;
normal Pi continues to use `models.json`.

Saving YAML rewrites its formatting and does not preserve comments.

## License

MIT
