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
model selection so credentials don't go to a different server.

For OpenAI-compatible and Ollama endpoints, choose **Discover from /models**.
Mark models with **Space** or **Ctrl+A**, then press **Enter** to add them.
**Esc** cancels discovery. If the request fails or takes more than 15 seconds,
you can retry or enter model IDs manually. For manual entry, paste one ID per
line or separate IDs with commas. Anthropic-compatible providers use manual entry.

New models default to text and image input with reasoning enabled up to `xhigh`.
Open `/model` to select a model after adding or renaming its provider.

### API keys for discovery

The add flow sends a typed key literally and stores it in plain text. For
existing providers, the re-probe command reads the stored key as follows:

- **Pi:** `$DEMO_KEY` reads the environment variable. A bare `DEMO_KEY` is literal.
- **OMP:** Use `DEMO_KEY` without a dollar sign. OMP checks the exact stored name
  in the environment and falls back to the literal string. If only `DEMO_KEY` is
  set, `$DEMO_KEY` stays literal. The manager warns you without rewriting the file.
- **Both:** `!command` uses the command's output. The `dummy` and `ollama`
  placeholders omit the Authorization header during discovery.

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
