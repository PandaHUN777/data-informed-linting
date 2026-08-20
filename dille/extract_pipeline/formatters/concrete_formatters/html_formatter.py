import html
import json
import re
from typing import Any, Mapping

from dille.extract_pipeline.formatters.base_formatter import BaseFormatter
from dille.extract_pipeline.formatters.concrete_formatters.json_formatter import _REFERENCES_KEY, JSONFormatter
from dille.extract_pipeline.pipeline_extracter import PipelineNode


class VisHTMLFormatter(BaseFormatter):
    KEY = "html"

    """
    Formatter that utilizes JSONFormatter to extract pipeline data and
    exports it to a single, self-contained interactive HTML file rendered
    with vis-network (https://visjs.github.io/vis-network/).

    Where PlantUMLFormatter produces a static text-based class diagram,
    this formatter produces a draggable, zoomable, searchable graph that
    just opens in a browser -- no PlantUML toolchain required.
    """

    # Hex color mapping based on node AST type (kept aligned with PlantUMLFormatter)
    TYPE_COLORS = {
        "Call": "#7EC8E3",  # Blue
        "Subscript": "#8FD694",  # Green
        "Name": "#F5E27A",  # Yellow
        "Attribute": "#F3A6B2",  # Pink
        "AssignName": "#F5E27A",  # Same as Name
        "Const": "#C9B6F0",  # Lavender
        "List": "#C9B6F0",  # Lavender
    }
    DEFAULT_COLOR = "#C7CBCF"  # Gray
    BROKEN_NODE_COLOR = "#F26D6D"  # Coral Red / Soft Alert
    LEAF_BORDER_COLOR = "#2E7D57"  # Dark Green outline for leaf nodes
    DEFAULT_BORDER_COLOR = "#5B6570"
    BROKEN_TYPE_LABEL = "Broken"
    UNKNOWN_TYPE_LABEL = "Unknown"

    # Highlight used inside tooltips for fields that act as/reference inputs
    INPUT_REF_HIGHLIGHT = "#FFE28A"

    def __init__(self) -> None:
        self._json_formatter = JSONFormatter()

    def export(self, pipelines: Mapping[str, PipelineNode]) -> str:
        # Extract the node metadata dictionary using JSONFormatter
        nodes_data: dict[str, dict[str, Any]] = self._json_formatter.export_as_dict(pipelines)
        return self.export_from(nodes_data)

    def export_from(self, nodes_data: dict[str, dict[str, Any]]) -> str:
        has_outgoing_edge = self._compute_nodes_with_outgoing_edges(nodes_data)

        vis_nodes = list()
        for node_id, data in nodes_data.items():
            vis_nodes.append(self._build_vis_node(node_id, data, has_outgoing_edge))

        vis_edges = self._build_vis_edges(nodes_data)
        legend_html = self._generate_legend_html()
        filters_html = self._generate_type_filters_html(nodes_data)

        return self._render_html(vis_nodes, vis_edges, legend_html, filters_html)

    # ------------------------------------------------------------------
    # Graph construction helpers
    # ------------------------------------------------------------------

    def _get_node_type_label(self, data: dict[str, Any]) -> str:
        if data.get("is_broken_node", False):
            return self.BROKEN_TYPE_LABEL
        return data.get("type", "") or self.UNKNOWN_TYPE_LABEL

    def _compute_nodes_with_outgoing_edges(self, nodes_data: dict[str, dict[str, Any]]) -> set:
        """A node has an "outgoing edge" if some other node references it
        (mirrors the leaf-node definition used by PlantUMLFormatter: the
        edge is drawn from the referenced node to the node referencing it)."""
        has_outgoing_edge = set()
        for node_id, data in nodes_data.items():
            references = data.get(_REFERENCES_KEY, list())
            for ref_id in set(references):
                if ref_id in nodes_data and ref_id != node_id:
                    has_outgoing_edge.add(ref_id)
        return has_outgoing_edge

    def _build_vis_edges(self, nodes_data: dict[str, dict[str, Any]]) -> list:
        vis_edges = list()
        drawn_edges = set()
        for node_id, data in nodes_data.items():
            references = data.get(_REFERENCES_KEY, list())
            for ref_id in set(references):
                if ref_id in nodes_data and ref_id != node_id:
                    edge_key = (ref_id, node_id)
                    if edge_key not in drawn_edges:
                        drawn_edges.add(edge_key)
                        edge = dict()
                        edge["id"] = f"{ref_id}->{node_id}"
                        edge["from"] = ref_id
                        edge["to"] = node_id
                        edge["label"] = str(ref_id)
                        edge["arrows"] = "to"
                        vis_edges.append(edge)
        return vis_edges

    def _build_vis_node(self, node_id: str, data: dict[str, Any], has_outgoing_edge: set) -> dict[str, Any]:
        is_broken = data.get("is_broken_node", False)
        node_type = self._get_node_type_label(data)

        if is_broken:
            title = "⚠️ Broken Node"
            color = self.BROKEN_NODE_COLOR
        else:
            raw_semantic = data.get("semantic_name", "")
            match = re.search(r'"([^"]*)"', str(raw_semantic))
            semantic_name = match.group(1) if match else ""

            title = f"{semantic_name}: {node_type}" if semantic_name else node_type
            color = self.TYPE_COLORS.get(node_type, self.DEFAULT_COLOR)

            # Override color for leaf nodes (no edge A -> B where B is some other node)
            if node_id not in has_outgoing_edge:
                color = self.TYPE_COLORS["AssignName"]

        is_leaf = (node_id not in has_outgoing_edge) and not is_broken
        tooltip_html = self._build_tooltip_html(data, is_broken)

        vis_node: dict[str, Any] = dict()
        vis_node["id"] = node_id
        vis_node["label"] = title
        vis_node["title"] = tooltip_html
        vis_node["shape"] = "box"
        vis_node["group"] = node_type

        node_color = dict()
        node_color["background"] = color
        node_color["border"] = self.LEAF_BORDER_COLOR if is_leaf else self.DEFAULT_BORDER_COLOR
        node_color["highlight"] = dict()
        node_color["highlight"]["background"] = color
        node_color["highlight"]["border"] = "#222222"
        vis_node["color"] = node_color

        vis_node["borderWidth"] = 3 if is_leaf else 1

        margin = dict()
        margin["top"] = 8
        margin["bottom"] = 8
        margin["left"] = 10
        margin["right"] = 10
        vis_node["margin"] = margin

        return vis_node

    def _build_tooltip_html(self, data: dict[str, Any], is_broken: bool) -> str:
        references = data.get(_REFERENCES_KEY, list())
        ref_set = {str(r) for r in references}

        def is_ref_target(val: Any) -> bool:
            if isinstance(val, list):
                return any(str(item) in ref_set for item in val)
            return str(val) in ref_set

        def render_field(field_label: str, raw_val: Any) -> str:
            val_str = _shorten_string(str(raw_val), width=80, placeholder="...")
            escaped = html.escape(val_str)
            escaped_label = html.escape(field_label)
            if is_ref_target(raw_val):
                style = f"background:{self.INPUT_REF_HIGHLIGHT};padding:0 2px;border-radius:2px;"
                return f'<b>{escaped_label}</b> = <span style="{style}">{escaped}</span>'
            return f"<b>{escaped_label}</b> = {escaped}"

        lines = list()

        if is_broken and "reason" in data:
            reason_val = _shorten_string(str(data["reason"]), width=160, placeholder="...")
            lines.append(f"<b>reason</b>: {html.escape(reason_val)}")

        parameters = data.get("parameters")
        if isinstance(parameters, dict):
            for param_name, param_val in parameters.items():
                lines.append(render_field(param_name, param_val))

        for field_name in ("value", "slice", "elements"):
            if field_name in data:
                lines.append(render_field(field_name, data[field_name]))

        if not lines:
            lines.append("<i>(no attributes)</i>")

        return "<br>".join(lines)

    def _generate_legend_html(self) -> str:
        seen_colors = set()
        rows = list()

        for node_type, color in self.TYPE_COLORS.items():
            if color in seen_colors:
                continue
            seen_colors.add(color)

            if node_type in ("Name", "AssignName"):
                label = "Name / AssignName"
            elif node_type in ("Const", "List"):
                label = "Const / List"
            else:
                label = node_type

            rows.append(self._legend_swatch_row(color, self.DEFAULT_BORDER_COLOR, 1, label))

        rows.append(self._legend_swatch_row(self.DEFAULT_COLOR, self.DEFAULT_BORDER_COLOR, 1, "Default / Other"))
        rows.append(self._legend_swatch_row(self.BROKEN_NODE_COLOR, self.DEFAULT_BORDER_COLOR, 1, "Broken Node"))
        rows.append(
            self._legend_swatch_row(self.TYPE_COLORS["AssignName"], self.LEAF_BORDER_COLOR, 3, "Leaf Node")
        )
        rows.append(
            f'<div class="legend-row"><span class="legend-swatch" '
            f'style="background:{self.INPUT_REF_HIGHLIGHT};border:1px solid {self.DEFAULT_BORDER_COLOR}">'
            f"</span> Referenced field</div>"
        )

        return "\n".join(rows)

    def _legend_swatch_row(self, bg_color: str, border_color: str, border_width: int, label: str) -> str:
        escaped_label = html.escape(label)
        return (
            f'<div class="legend-row"><span class="legend-swatch" '
            f'style="background:{bg_color};border:{border_width}px solid {border_color}">'
            f"</span> {escaped_label}</div>"
        )

    def _generate_type_filters_html(self, nodes_data: dict[str, dict[str, Any]]) -> str:
        present_types = set()
        for data in nodes_data.values():
            present_types.add(self._get_node_type_label(data))

        rows = list()
        for node_type in sorted(present_types):
            escaped_type = html.escape(node_type)
            swatch_color = (
                self.BROKEN_NODE_COLOR
                if node_type == self.BROKEN_TYPE_LABEL
                else self.TYPE_COLORS.get(node_type, self.DEFAULT_COLOR)
            )
            rows.append(
                f'<label class="filter-row">'
                f'<input type="checkbox" class="type-filter-checkbox" data-type="{escaped_type}" checked>'
                f'<span class="legend-swatch" style="background:{swatch_color};'
                f'border:1px solid {self.DEFAULT_BORDER_COLOR}"></span>'
                f"{escaped_type}"
                f"</label>"
            )

        return "\n".join(rows)

    # ------------------------------------------------------------------
    # HTML rendering
    # ------------------------------------------------------------------

    def _render_html(self, vis_nodes: list, vis_edges: list, legend_html: str, filters_html: str) -> str:
        nodes_json = json.dumps(vis_nodes)
        edges_json = json.dumps(vis_edges)

        rendered = _HTML_TEMPLATE
        rendered = rendered.replace("__NODES_JSON__", nodes_json)
        rendered = rendered.replace("__EDGES_JSON__", edges_json)
        rendered = rendered.replace("__LEGEND_HTML__", legend_html)
        rendered = rendered.replace("__FILTERS_HTML__", filters_html)
        rendered = rendered.replace("__NODE_COUNT__", str(len(vis_nodes)))
        rendered = rendered.replace("__EDGE_COUNT__", str(len(vis_edges)))
        return rendered


def _shorten_string(s: str, width: int, placeholder: str) -> str:
    if len(s) > width:
        return s[: width - len(placeholder)] + placeholder
    return s


_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Pipeline Graph</title>
<script src="https://unpkg.com/vis-network/standalone/umd/vis-network.min.js"></script>
<style>
  :root {
    --bg: #f4f5f7;
    --panel-bg: #ffffff;
    --border: #dde1e6;
    --text: #2a2f36;
    --muted: #6b7280;
    --accent: #3b6fd6;
  }
  * { box-sizing: border-box; }
  html, body { height: 100%; margin: 0; }
  body {
    font-family: "Segoe UI", Roboto, -apple-system, sans-serif;
    background: var(--bg);
    color: var(--text);
    display: flex;
    flex-direction: column;
  }
  header {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 10px 16px;
    background: var(--panel-bg);
    border-bottom: 1px solid var(--border);
    box-shadow: 0 1px 3px rgba(0,0,0,0.05);
    z-index: 5;
    flex-wrap: wrap;
  }
  header h1 {
    font-size: 15px;
    font-weight: 600;
    margin: 0;
    margin-right: 8px;
    white-space: nowrap;
  }
  #search {
    flex: 1;
    min-width: 140px;
    max-width: 320px;
    padding: 6px 10px;
    border: 1px solid var(--border);
    border-radius: 6px;
    font-size: 13px;
    outline: none;
  }
  #search:focus { border-color: var(--accent); }
  button.toolbtn {
    padding: 6px 12px;
    border: 1px solid var(--border);
    background: var(--panel-bg);
    border-radius: 6px;
    font-size: 13px;
    cursor: pointer;
    color: var(--text);
    white-space: nowrap;
  }
  button.toolbtn:hover { background: #eef1f5; }
  button.toolbtn.active { background: var(--accent); color: white; border-color: var(--accent); }
  #hint { font-size: 12px; color: var(--muted); white-space: nowrap; }
  #stats { margin-left: auto; font-size: 12px; color: var(--muted); white-space: nowrap; }
  #main { position: relative; flex: 1; min-height: 0; }
  #network { width: 100%; height: 100%; background: var(--bg); }

  .side-panel {
    position: absolute;
    top: 14px;
    background: var(--panel-bg);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px 14px;
    font-size: 12px;
    box-shadow: 0 2px 8px rgba(0,0,0,0.08);
    max-width: 220px;
    max-height: calc(100% - 28px);
    overflow-y: auto;
  }
  /* Both panels live in the top corners so they never collide with
     vis-network's own zoom / navigation buttons, which sit bottom-right. */
  #legend { right: 14px; }
  #filters { left: 14px; }

  .side-panel h2 { font-size: 12px; margin: 0 0 6px 0; color: var(--muted); font-weight: 600; }
  .legend-row { display: flex; align-items: center; gap: 6px; margin: 3px 0; }
  .filter-row { display: flex; align-items: center; gap: 6px; margin: 3px 0; cursor: pointer; }
  .filter-row input { margin: 0; cursor: pointer; }
  .legend-swatch { width: 14px; height: 14px; border-radius: 3px; flex-shrink: 0; }
</style>
</head>
<body>

<header>
  <h1>Pipeline Graph</h1>
  <input id="search" type="text" placeholder="Search node id or label...">
  <button class="toolbtn" id="fitBtn">Fit</button>
  <button class="toolbtn" id="physicsBtn">Physics: Off</button>
  <button class="toolbtn" id="edgeLabelsBtn">Edge labels: Off</button>
  <button class="toolbtn" id="resetBtn">Show all nodes</button>
  <span id="hint">Double-click a node to hide it</span>
  <span id="stats">__NODE_COUNT__ nodes &middot; __EDGE_COUNT__ edges</span>
</header>

<div id="main">
  <div id="network"></div>
  <div id="legend" class="side-panel">
    <h2>Node types &amp; colors</h2>
    __LEGEND_HTML__
  </div>
  <div id="filters" class="side-panel">
    <h2>Show node types</h2>
    __FILTERS_HTML__
  </div>
</div>

<script>
  const nodesData = __NODES_JSON__;
  const edgesData = __EDGES_JSON__;

  // Kept untouched so type filters and "Show all nodes" can fully restore
  // the original graph from scratch.
  const originalNodes = JSON.parse(JSON.stringify(nodesData));
  const originalEdges = JSON.parse(JSON.stringify(edgesData));

  const nodes = new vis.DataSet(JSON.parse(JSON.stringify(nodesData)));
  const edges = new vis.DataSet(JSON.parse(JSON.stringify(edgesData)));

  const container = document.getElementById("network");
  const data = { nodes: nodes, edges: edges };

  const options = {
    layout: {
      hierarchical: {
        enabled: true,
        direction: "LR",
        sortMethod: "directed",
        levelSeparation: 220,
        nodeSpacing: 110,
        treeSpacing: 160,
        blockShifting: true,
        edgeMinimization: true,
        parentCentralization: true
      }
    },
    physics: {
      enabled: false,
      solver: "hierarchicalRepulsion",
      hierarchicalRepulsion: {
        nodeDistance: 140,
        springLength: 140,
        springConstant: 0.03,
        avoidOverlap: 0.6
      },
      stabilization: { iterations: 250 }
    },
    interaction: {
      hover: true,
      tooltipDelay: 100,
      navigationButtons: true,
      keyboard: true,
      multiselect: true
    },
    edges: {
      color: { color: "#adb3ba", highlight: "#3b6fd6", hover: "#8a9099" },
      smooth: { type: "cubicBezier", forceDirection: "horizontal", roundness: 0.45 },
      // Labels always carry real text; visibility is toggled globally via
      // font size below (0 = hidden) so a single setOptions call flips
      // every edge at once, avoiding per-edge update races.
      font: { size: 0, align: "top", color: "#6b7280", strokeWidth: 0 },
      arrows: { to: { enabled: true, scaleFactor: 0.6 } }
    },
    nodes: {
      font: { size: 13, face: "Segoe UI, Roboto, sans-serif", multi: "html" },
      shadow: { enabled: true, size: 6, x: 1, y: 2, color: "rgba(0,0,0,0.12)" }
    }
  };

  const network = new vis.Network(container, data, options);

  // --- Physics toggle (off by default) ---------------------------------
  let physicsOn = false;
  document.getElementById("physicsBtn").addEventListener("click", function () {
    physicsOn = !physicsOn;
    network.setOptions({ physics: { enabled: physicsOn } });
    const btn = document.getElementById("physicsBtn");
    btn.textContent = "Physics: " + (physicsOn ? "On" : "Off");
    btn.classList.toggle("active", physicsOn);
  });

  document.getElementById("fitBtn").addEventListener("click", function () {
    network.fit({ animation: true });
  });

  // --- Search / highlight ------------------------------------------------
  document.getElementById("search").addEventListener("input", function (e) {
    const q = e.target.value.trim().toLowerCase();

    if (!q) {
      nodes.forEach(function (n) { nodes.update({ id: n.id, hidden: false }); });
      edges.forEach(function (ed) { edges.update({ id: ed.id, hidden: false }); });
      return;
    }

    const matched = new Set();
    nodes.forEach(function (n) {
      const label = (n.label || "").toLowerCase();
      const id = String(n.id).toLowerCase();
      if (label.includes(q) || id.includes(q)) {
        matched.add(n.id);
      }
    });

    nodes.forEach(function (n) {
      nodes.update({ id: n.id, hidden: !matched.has(n.id) });
    });
    edges.forEach(function (ed) {
      edges.update({ id: ed.id, hidden: !(matched.has(ed.from) && matched.has(ed.to)) });
    });
  });

  // --- Edge label toggle (off by default) --------------------------------
  let edgeLabelsOn = false;

  document.getElementById("edgeLabelsBtn").addEventListener("click", function () {
    edgeLabelsOn = !edgeLabelsOn;
    network.setOptions({ edges: { font: { size: edgeLabelsOn ? 10 : 0 } } });
    const btn = document.getElementById("edgeLabelsBtn");
    btn.textContent = "Edge labels: " + (edgeLabelsOn ? "On" : "Off");
    btn.classList.toggle("active", edgeLabelsOn);
  });

  // --- Hide node + rewire predecessors -> successors ----------------------
  let bypassCounter = 0;
  const manuallyHiddenIds = new Set();
  const disabledTypes = new Set();

  function htmlEscape(s) {
    return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  }

  // Rewires around nodeId using whatever is currently in the live
  // dataset, so repeated/chained hides collapse correctly.
  function hideNodeInPlace(nodeId) {
    if (!nodes.get(nodeId)) { return; }

    const incoming = edges.get({ filter: function (e) { return e.to === nodeId; } });
    const outgoing = edges.get({ filter: function (e) { return e.from === nodeId; } });

    const seenPairs = new Set();
    incoming.forEach(function (inE) {
      outgoing.forEach(function (outE) {
        const predId = inE.from;
        const succId = outE.to;
        if (predId === succId) { return; }

        const pairKey = predId + "=>" + succId;
        if (seenPairs.has(pairKey)) { return; }
        seenPairs.add(pairKey);

        const existing = edges.get({ filter: function (e) { return e.from === predId && e.to === succId; } });
        if (existing.length > 0) { return; }

        bypassCounter += 1;
        edges.add({
          id: "bypass::" + predId + "->" + succId + "::" + bypassCounter,
          from: predId,
          to: succId,
          label: String(predId),
          arrows: "to",
          dashes: true,
          color: { color: "#b7bec6", highlight: "#3b6fd6", hover: "#9aa2ab" },
          title: "Bypass edge (through hidden node " + htmlEscape(nodeId) + ")"
        });
      });
    });

    const edgeIdsToRemove = incoming.map(function (e) { return e.id; })
      .concat(outgoing.map(function (e) { return e.id; }));
    if (edgeIdsToRemove.length > 0) { edges.remove(edgeIdsToRemove); }

    nodes.remove(nodeId);
  }

  network.on("doubleClick", function (params) {
    if (params.nodes && params.nodes.length > 0) {
      const nodeId = params.nodes[0];
      manuallyHiddenIds.add(nodeId);
      hideNodeInPlace(nodeId);
    }
  });

  // Rebuilds the whole graph from the original data, then re-applies both
  // the manual per-node hides and the type checkboxes. Used whenever a
  // type filter changes, since that's inherently a bulk recompute.
  function rebuildGraph() {
    bypassCounter = 0;
    nodes.clear();
    edges.clear();
    nodes.add(JSON.parse(JSON.stringify(originalNodes)));
    edges.add(JSON.parse(JSON.stringify(originalEdges)));

    const idsToHide = new Set(manuallyHiddenIds);
    originalNodes.forEach(function (n) {
      if (disabledTypes.has(n.group)) {
        idsToHide.add(n.id);
      }
    });

    idsToHide.forEach(function (id) {
      hideNodeInPlace(id);
    });

    network.setOptions({ edges: { font: { size: edgeLabelsOn ? 10 : 0 } } });
  }

  document.querySelectorAll(".type-filter-checkbox").forEach(function (checkbox) {
    checkbox.addEventListener("change", function () {
      const nodeType = checkbox.getAttribute("data-type");
      if (checkbox.checked) {
        disabledTypes.delete(nodeType);
      } else {
        disabledTypes.add(nodeType);
      }
      rebuildGraph();
      network.fit({ animation: true });
    });
  });

  document.getElementById("resetBtn").addEventListener("click", function () {
    manuallyHiddenIds.clear();
    disabledTypes.clear();
    document.querySelectorAll(".type-filter-checkbox").forEach(function (checkbox) {
      checkbox.checked = true;
    });
    rebuildGraph();
    network.fit({ animation: true });
  });
</script>

</body>
</html>
"""
