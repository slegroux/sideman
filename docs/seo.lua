--[[
Search metadata for pages that don't write their own.

- `description`: from the front matter if there, else the page's subtitle when it is a full
  sentence's worth, else its first paragraph, cut at a word before 155 characters.
- PAGES holds a search title and description for pages whose own title says too little
  out of context. They live here because editing a .qmd with cells discards its frozen output.

Nothing visible on the page changes.
]]

local LIMIT = 155

local PAGES = {
  ["TOOLS.md"] = { title = "Ableton Live MCP tool reference",
    description = "Every Sideman MCP tool for Ableton Live, with signatures: read and set any parameter, write MIDI notes, automate, load devices and listen to the mix." },
  ["CLIENT.md"] = { title = "Control Ableton Live from Python",
    description = "The Sideman Python client for Ableton Live 12: every method, with signatures, over the same engine and paths as the MCP tools." },
  ["PROTOCOL.md"] = { title = "Wire protocol for Ableton Live",
    description = "What the Sideman MCP server and Python client speak to the Remote Script inside Ableton Live. Read it before adding an op or writing a client." },
  ["CONVENTIONS.md"] = { title = "Conventions: paths, undo, observers",
    description = "The rules every Sideman tool and client method share: paths, undo, observers, and the places Ableton Live behaves differently from how it reads." },
}

local function stringify(x) return (pandoc.utils.stringify(x):gsub("%s+", " "):gsub("^ ", ""):gsub(" $", "")) end

local function clip(s)
  if utf8.len(s) <= LIMIT then return s end
  local cut = s:sub(1, utf8.offset(s, LIMIT) - 1)
  -- end on a sentence when a good part of the text fits, otherwise on a word
  local sentence = cut:match("^(.*[%.%?!])%s")
  if sentence and #sentence >= 70 then return sentence end
  return (cut:gsub("%s+%S*$", ""):gsub("[,;:%s]+$", "")) .. "…"
end

local function first_paragraph(blocks)
  for _, b in ipairs(blocks) do
    if b.t == "Para" then
      local s = stringify(b)
      if #s >= 50 then return s end
    elseif b.t == "Div" and b.classes and not b.classes:includes("cell") then
      local s = first_paragraph(b.content)
      if s then return s end
    end
  end
end

function Pandoc(doc)
  local file = (quarto.doc.input_file or ""):gsub("\\", "/")
  for path, page in pairs(PAGES) do
    if file:sub(-#path - 1) == "/" .. path then
      if page.title then doc.meta.pagetitle = page.title end
      doc.meta["description-meta"] = page.description
      return doc
    end
  end
  if doc.meta.description or doc.meta["description-meta"] then return nil end
  local sub = doc.meta.subtitle and stringify(doc.meta.subtitle) or ""
  local s = #sub >= 50 and sub or first_paragraph(doc.blocks)
  if s then doc.meta["description-meta"] = clip(s) end
  return doc
end
