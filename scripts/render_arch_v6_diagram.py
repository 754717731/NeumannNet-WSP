# -*- coding: utf-8 -*-
"""Generate Publication-Grade Vector Architecture Diagram (SVG + Retina PNG) for NeumannNet v6.0.

Design principles:
  - Clean CVPR/ICLR macro + micro-module layout (white canvas, generous whitespace, zero overlapping lines).
  - Strictly ZERO parentheses anywhere in visible text.
  - Ultra-concise 1-3 word box labels with muted Morandi/Nordic pastel palette.
  - Highlights v6.0's three algebraic upgrades:
      1. O(log2 T) Dyadic Semigroup Scan & Kogge-Stone Carry-Lookahead Core
      2. 0-Param Canonical Hadamard Multi-Width Span-MAR Scan (-1.32M params)
      3. Strictly-Causal Mid-Layer Orthogonal Subspace Write-Back (L8, L12, L16 OSLW)
  - Outputs standalone editable SVG + 2x HiDPI PNG via headless Chrome/Edge.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

W, H = 1840, 976

SVG_BODY = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">
  <defs>
    <style>
      text {{
        font-family: "Segoe UI", "Inter", "Helvetica Neue", Arial, sans-serif;
        fill: #1E293B;
      }}
      .title-main {{ font-size: 20px; font-weight: 700; fill: #0F172A; letter-spacing: 0.2px; }}
      .lane-label {{ font-size: 13px; font-weight: 700; letter-spacing: 0.25px; }}
      .box-title {{ font-size: 13.5px; font-weight: 600; fill: #1E293B; }}
      .box-sub {{ font-size: 11px; font-weight: 500; fill: #475569; }}
      .edge-lbl {{ font-size: 11.5px; font-weight: 600; fill: #475569; }}
      .math-lbl {{ font-size: 12.5px; font-weight: 700; font-style: italic; fill: #334155; }}
      .op-txt {{ font-size: 14px; font-weight: 700; fill: #334155; }}
      .legend-txt {{ font-size: 12px; font-weight: 600; fill: #334155; }}
      .arrow {{ fill: none; stroke: #475569; stroke-width: 1.8; stroke-linecap: round; stroke-linejoin: round; }}
      .arrow-blue {{ fill: none; stroke: #4A7B9D; stroke-width: 1.9; stroke-linecap: round; stroke-linejoin: round; }}
      .arrow-amber {{ fill: none; stroke: #B87344; stroke-width: 1.9; stroke-linecap: round; stroke-linejoin: round; }}
      .arrow-teal {{ fill: none; stroke: #367B6A; stroke-width: 1.9; stroke-linecap: round; stroke-linejoin: round; }}
      .arrow-purple {{ fill: none; stroke: #6C62A6; stroke-width: 1.9; stroke-dasharray: 6 4; stroke-linecap: round; stroke-linejoin: round; }}
      .arrow-loop {{ fill: none; stroke: #367B6A; stroke-width: 1.7; stroke-dasharray: 5 3; stroke-linecap: round; stroke-linejoin: round; }}
    </style>

    <marker id="ah" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="#475569"/>
    </marker>
    <marker id="ah-blue" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="#4A7B9D"/>
    </marker>
    <marker id="ah-amber" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="#B87344"/>
    </marker>
    <marker id="ah-teal" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="#367B6A"/>
    </marker>
    <marker id="ah-purple" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="#6C62A6"/>
    </marker>

    <filter id="card-shadow" x="-3%" y="-3%" width="106%" height="108%">
      <feDropShadow dx="0" dy="1.5" stdDeviation="2.2" flood-color="#0F172A" flood-opacity="0.06"/>
    </filter>
  </defs>

  <!-- Pure White Canvas -->
  <rect x="0" y="0" width="{W}" height="{H}" fill="#FFFFFF"/>

  <!-- Subtle Center Vertical Divider -->
  <line x1="948" y1="28" x2="948" y2="886" stroke="#CBD5E1" stroke-width="1.6" stroke-dasharray="7 6"/>

  <!-- =================================================================== -->
  <!-- PANEL A: LEFT COLUMN — OVERALL DUAL-RAIL NEUMANNNET V6.0 ARCH       -->
  <!-- =================================================================== -->
  <text x="474" y="42" text-anchor="middle" class="title-main">A. NeumannNet v6.0 Dual-Rail Architecture</text>

  <!-- Soft Semantic Rail Backdrop -->
  <rect x="44" y="220" width="228" height="516" rx="16" fill="#F3F8FC" stroke="#B7D4E8" stroke-width="1.5"/>
  <text x="158" y="248" text-anchor="middle" class="lane-label" fill="#3A6B8C">Frozen Semantic Rail</text>
  <text x="158" y="266" text-anchor="middle" class="box-sub" fill="#5A83A0">Qwen3-4B · Locked W₀</text>

  <!-- Programmable Hard Rail Backdrop -->
  <rect x="336" y="220" width="576" height="516" rx="16" fill="#F2FAF7" stroke="#B2DBD0" stroke-width="1.5"/>
  <text x="358" y="248" text-anchor="start" class="lane-label" fill="#2E6F5E">Programmable Digital Hard Rail</text>
  <text x="358" y="266" text-anchor="start" class="box-sub" fill="#4B8374">4.45M Total · Zero-BP Slots</text>

  <!-- BOTTOM: Input Tokens + Token Embedding -->
  <g transform="translate(86, 834)">
    <rect x="0" y="0" width="32" height="26" rx="5" fill="#DCECF9" stroke="#5D8BB0" stroke-width="1.3"/>
    <text x="16" y="17" text-anchor="middle" class="box-sub" fill="#1E293B">t₁</text>
    <rect x="38" y="0" width="32" height="26" rx="5" fill="#DCECF9" stroke="#5D8BB0" stroke-width="1.3"/>
    <text x="54" y="17" text-anchor="middle" class="box-sub" fill="#1E293B">t₂</text>
    <text x="86" y="18" text-anchor="middle" class="box-sub">···</text>
    <rect x="102" y="0" width="36" height="26" rx="5" fill="#DCECF9" stroke="#5D8BB0" stroke-width="1.3"/>
    <text x="120" y="17" text-anchor="middle" class="box-sub" fill="#1E293B">t_L</text>
    <text x="70" y="46" text-anchor="middle" class="edge-lbl">Input Tokens</text>
  </g>

  <rect x="72" y="762" width="172" height="44" rx="10" fill="#E8EEF4" stroke="#64748B" stroke-width="1.5" filter="url(#card-shadow)"/>
  <text x="158" y="789" text-anchor="middle" class="box-title">Token Embedding</text>
  <path d="M 158 832 L 158 810" class="arrow" marker-end="url(#ah)"/>

  <!-- Frozen Backbone Stacked Blocks -->
  <rect x="72" y="654" width="172" height="54" rx="11" fill="#DCECF9" stroke="#4A7B9D" stroke-width="1.6" filter="url(#card-shadow)"/>
  <text x="158" y="678" text-anchor="middle" class="box-title">Layers 1 – 7</text>
  <text x="158" y="695" text-anchor="middle" class="box-sub">GQA · RoPE · SwiGLU</text>

  <rect x="72" y="544" width="172" height="58" rx="11" fill="#EAE6F8" stroke="#6C62A6" stroke-width="1.7" filter="url(#card-shadow)"/>
  <text x="158" y="569" text-anchor="middle" class="box-title" fill="#3B3468">Layers 8 – 16</text>
  <text x="158" y="587" text-anchor="middle" class="box-sub" fill="#5A5190">Mid-Layer OSLW Hooks</text>

  <rect x="72" y="438" width="172" height="54" rx="11" fill="#DCECF9" stroke="#4A7B9D" stroke-width="1.6" filter="url(#card-shadow)"/>
  <text x="158" y="462" text-anchor="middle" class="box-title">Layers 17 – 24</text>
  <text x="158" y="479" text-anchor="middle" class="box-sub">Frozen Transformer</text>

  <rect x="72" y="330" width="172" height="54" rx="11" fill="#DCECF9" stroke="#4A7B9D" stroke-width="1.6" filter="url(#card-shadow)"/>
  <text x="158" y="354" text-anchor="middle" class="box-title">Layers 25 – 36</text>
  <text x="158" y="371" text-anchor="middle" class="box-sub">Frozen Transformer</text>

  <!-- Backbone Vertical Flow -->
  <path d="M 158 762 L 158 712" class="arrow-blue" marker-end="url(#ah-blue)"/>
  <path d="M 158 654 L 158 606" class="arrow-blue" marker-end="url(#ah-blue)"/>
  <path d="M 158 544 L 158 496" class="arrow-blue" marker-end="url(#ah-blue)"/>
  <path d="M 158 438 L 158 388" class="arrow-blue" marker-end="url(#ah-blue)"/>
  <text x="142" y="742" text-anchor="end" class="math-lbl">h₀</text>
  <text x="142" y="636" text-anchor="end" class="math-lbl">h₇</text>
  <text x="142" y="524" text-anchor="end" class="math-lbl">h₁₆</text>
  <text x="142" y="418" text-anchor="end" class="math-lbl">h₂₄</text>

  <!-- HARD RAIL: Bridges with Hadamard Scan left and Lexical Conv1d right for zero crossings -->
  <rect x="364" y="646" width="196" height="62" rx="11" fill="#EAE6F8" stroke="#6C62A6" stroke-width="1.7" filter="url(#card-shadow)"/>
  <text x="462" y="673" text-anchor="middle" class="box-title" fill="#3B3468">Hadamard Scan</text>
  <text x="462" y="692" text-anchor="middle" class="box-sub" fill="#5A5190">0 Params · 1–8 N-Gram</text>

  <rect x="584" y="646" width="178" height="62" rx="11" fill="#FCEAD7" stroke="#BA7648" stroke-width="1.6" filter="url(#card-shadow)"/>
  <text x="673" y="673" text-anchor="middle" class="box-title">Lexical Conv1d</text>
  <text x="673" y="692" text-anchor="middle" class="box-sub">Zero Attention · cummax</text>

  <!-- Cross-Rail Feeds with ZERO crossing lines -->
  <path d="M 244 784 L 462 784 L 462 712" class="arrow-purple" marker-end="url(#ah-purple)"/>
  <path d="M 462 784 L 673 784 L 673 712" class="arrow-amber" marker-end="url(#ah-amber)"/>
  <text x="352" y="776" text-anchor="middle" class="math-lbl">h_emb0 · IDs</text>

  <!-- h24 to Relation Head routed cleanly along x=322 into top-left of Hadamard Scan -->
  <path d="M 244 465 L 322 465 L 322 612 L 424 612 L 424 642" class="arrow-amber" marker-end="url(#ah-amber)"/>
  <!-- Mid-Layer OSLW Write-Back from LEFT side of Hadamard Scan along x=302 to Layers 8-16 with ZERO crossings -->
  <path d="M 364 677 L 302 677 L 302 573 L 248 573" class="arrow-purple" marker-end="url(#ah-purple)"/>
  <text x="275" y="563" text-anchor="middle" class="box-sub" fill="#5A5190">OSLW</text>

  <!-- Bounded Digital Register Bus r_bus -->
  <rect x="364" y="532" width="398" height="50" rx="10" fill="#FFFFFF" stroke="#367B6A" stroke-width="1.7" filter="url(#card-shadow)"/>
  <text x="415" y="562" text-anchor="middle" class="box-title" fill="#2A6355">Bus r_bus</text>
  <rect x="464" y="543" width="66" height="28" rx="6" fill="#E6E4F6" stroke="#6C62A6" stroke-width="1.2"/>
  <text x="497" y="561" text-anchor="middle" class="box-sub" fill="#3B3468">Logic</text>
  <rect x="536" y="543" width="66" height="28" rx="6" fill="#FCEAD7" stroke="#BA7648" stroke-width="1.2"/>
  <text x="569" y="561" text-anchor="middle" class="box-sub" fill="#7D4924">Arith</text>
  <rect x="608" y="543" width="66" height="28" rx="6" fill="#D5EFE6" stroke="#367B6A" stroke-width="1.2"/>
  <text x="641" y="561" text-anchor="middle" class="box-sub" fill="#24594C">DFA</text>
  <rect x="680" y="543" width="72" height="28" rx="6" fill="#DCECF9" stroke="#4A7B9D" stroke-width="1.2"/>
  <text x="716" y="561" text-anchor="middle" class="box-sub" fill="#2C5573">MAR</text>

  <!-- Bridges to r_bus -->
  <path d="M 488 646 L 488 586" class="arrow-teal" marker-end="url(#ah-teal)"/>
  <path d="M 673 646 L 673 586" class="arrow-teal" marker-end="url(#ah-teal)"/>

  <!-- Dyadic Slotted Digital Core Container -->
  <rect x="364" y="340" width="398" height="148" rx="13" fill="#E3F4EE" stroke="#367B6A" stroke-width="1.7" filter="url(#card-shadow)"/>
  <text x="563" y="364" text-anchor="middle" class="box-title" fill="#23574A">Dyadic Digital Core · O log₂T Depth</text>

  <!-- 4 Crisp Cartridge Slots -->
  <rect x="380" y="380" width="82" height="90" rx="9" fill="#FFFFFF" stroke="#6C62A6" stroke-width="1.4"/>
  <text x="421" y="412" text-anchor="middle" class="box-title">Slot 0</text>
  <text x="421" y="432" text-anchor="middle" class="box-sub">Logic</text>
  <text x="421" y="454" text-anchor="middle" class="box-sub" fill="#6C62A6">CE₀</text>

  <rect x="474" y="380" width="82" height="90" rx="9" fill="#FFFFFF" stroke="#BA7648" stroke-width="1.4"/>
  <text x="515" y="412" text-anchor="middle" class="box-title">Slot 2</text>
  <text x="515" y="432" text-anchor="middle" class="box-sub">BCD Scan</text>
  <text x="515" y="454" text-anchor="middle" class="box-sub" fill="#BA7648">CE₂</text>

  <rect x="568" y="380" width="82" height="90" rx="9" fill="#FFFFFF" stroke="#4A7B9D" stroke-width="1.4"/>
  <text x="609" y="412" text-anchor="middle" class="box-title">Slot 3</text>
  <text x="609" y="432" text-anchor="middle" class="box-sub">Fact KV</text>
  <text x="609" y="454" text-anchor="middle" class="box-sub" fill="#4A7B9D">CE₃</text>

  <rect x="662" y="380" width="82" height="90" rx="9" fill="#FFFFFF" stroke="#367B6A" stroke-width="1.4"/>
  <text x="703" y="412" text-anchor="middle" class="box-title">Slot 4</text>
  <text x="703" y="432" text-anchor="middle" class="box-sub">Dyadic DFA</text>
  <text x="703" y="454" text-anchor="middle" class="box-sub" fill="#367B6A">CE₄</text>

  <!-- r_bus -> Slotted Core -->
  <path d="M 563 532 L 563 492" class="arrow-teal" marker-end="url(#ah-teal)"/>
  <text x="578" y="516" text-anchor="start" class="box-sub" fill="#2E6F5E">Bounded ±4</text>

  <!-- WSP Direct Weight Compiler (Lavender) -->
  <rect x="786" y="362" width="112" height="104" rx="12" fill="#EAE6F8" stroke="#6C62A6" stroke-width="1.6" filter="url(#card-shadow)"/>
  <text x="842" y="394" text-anchor="middle" class="box-title" fill="#3B3468">WSP</text>
  <text x="842" y="414" text-anchor="middle" class="box-title" fill="#3B3468">Compiler</text>
  <text x="842" y="436" text-anchor="middle" class="box-sub" fill="#5A5190">Zero Backprop</text>
  <text x="842" y="452" text-anchor="middle" class="box-sub" fill="#5A5190">Direct Burn</text>
  <path d="M 786 414 L 766 414" class="arrow-purple" marker-end="url(#ah-purple)"/>

  <!-- TOP READOUT MODULES INSIDE HARD RAIL -->
  <rect x="386" y="282" width="166" height="40" rx="9" fill="#FCEAD7" stroke="#BA7648" stroke-width="1.5" filter="url(#card-shadow)"/>
  <text x="469" y="307" text-anchor="middle" class="box-title">Readout MLP</text>

  <rect x="596" y="282" width="166" height="40" rx="9" fill="#EAE6F8" stroke="#6C62A6" stroke-width="1.5" filter="url(#card-shadow)"/>
  <text x="679" y="307" text-anchor="middle" class="box-title" fill="#3B3468">Pure-BF16 MAR</text>

  <path d="M 469 340 L 469 326" class="arrow-teal" marker-end="url(#ah-teal)"/>
  <path d="M 679 340 L 679 326" class="arrow-teal" marker-end="url(#ah-teal)"/>

  <!-- TOP FUSION ZONE -->
  <rect x="218" y="150" width="160" height="44" rx="10" fill="#F5E4E8" stroke="#A65D72" stroke-width="1.6" filter="url(#card-shadow)"/>
  <text x="298" y="177" text-anchor="middle" class="box-title" fill="#6F3244">CE Gated Bypass</text>

  <path d="M 244 357 L 290 357 L 290 198" class="arrow-blue" marker-end="url(#ah-blue)"/>
  <text x="280" y="206" text-anchor="end" class="math-lbl">h_soft</text>

  <path d="M 386 302 L 314 302 L 314 198" class="arrow-amber" marker-end="url(#ah-amber)"/>

  <rect x="434" y="88" width="160" height="44" rx="10" fill="#DCECF9" stroke="#4A7B9D" stroke-width="1.6" filter="url(#card-shadow)"/>
  <text x="514" y="115" text-anchor="middle" class="box-title">Frozen LM Head</text>

  <path d="M 298 150 L 298 110 L 430 110" class="arrow" marker-end="url(#ah)"/>

  <circle cx="679" cy="110" r="16" fill="#FFFFFF" stroke="#475569" stroke-width="1.8"/>
  <text x="679" y="116" text-anchor="middle" class="op-txt">⊕</text>

  <path d="M 594 110 L 659 110" class="arrow" marker-end="url(#ah)"/>
  <path d="M 679 282 L 679 130" class="arrow-purple" marker-end="url(#ah-purple)"/>

  <rect x="748" y="88" width="144" height="44" rx="10" fill="#E8EEF4" stroke="#475569" stroke-width="1.6" filter="url(#card-shadow)"/>
  <text x="820" y="115" text-anchor="middle" class="box-title">Output Logits</text>
  <path d="M 695 110 L 744 110" class="arrow" marker-end="url(#ah)"/>


  <!-- =================================================================== -->
  <!-- PANEL B: TOP-RIGHT — 0-PARAM HADAMARD SCAN & MID-LAYER OSLW         -->
  <!-- =================================================================== -->
  <text x="1394" y="42" text-anchor="middle" class="title-main">B. 0-Param Hadamard Scan &amp; Mid-Layer OSLW</text>

  <rect x="984" y="66" width="820" height="368" rx="16" fill="#FAF8FE" stroke="#D3CCE8" stroke-width="1.5"/>

  <!-- Stream 1: 0-Param Hadamard Multi-Width Scan -->
  <rect x="1008" y="88" width="772" height="142" rx="12" fill="#FFFFFF" stroke="#D3CCE8" stroke-width="1.3"/>
  <text x="1028" y="112" class="lane-label" fill="#4E4585">Stream 1 · 0-Param Hadamard Span-MAR Scan</text>

  <rect x="1026" y="138" width="96" height="48" rx="9" fill="#DCECF9" stroke="#4A7B9D" stroke-width="1.5"/>
  <text x="1074" y="160" text-anchor="middle" class="box-title">Token IDs</text>
  <text x="1074" y="176" text-anchor="middle" class="box-sub">Space Canon</text>

  <rect x="1148" y="138" width="118" height="48" rx="9" fill="#EAE6F8" stroke="#6C62A6" stroke-width="1.5"/>
  <text x="1207" y="160" text-anchor="middle" class="box-title">Sign Proj</text>
  <text x="1207" y="176" text-anchor="middle" class="box-sub">Exact ±1</text>

  <rect x="1292" y="138" width="142" height="48" rx="9" fill="#EAE6F8" stroke="#6C62A6" stroke-width="1.6"/>
  <text x="1363" y="160" text-anchor="middle" class="box-title">Hadamard Roll</text>
  <text x="1363" y="176" text-anchor="middle" class="box-sub">⊙ Width 1 – 8</text>

  <!-- Rel XOR Circle -->
  <circle cx="1484" cy="162" r="17" fill="#EAE6F8" stroke="#6C62A6" stroke-width="1.7"/>
  <text x="1484" y="168" text-anchor="middle" class="op-txt" fill="#3B3468">⊙</text>
  <text x="1484" y="198" text-anchor="middle" class="box-sub" fill="#5A5190">Rel XOR</text>

  <rect x="1532" y="138" width="114" height="48" rx="9" fill="#D8F0E8" stroke="#367B6A" stroke-width="1.5"/>
  <text x="1589" y="160" text-anchor="middle" class="box-title">Longest Hit</text>
  <text x="1589" y="176" text-anchor="middle" class="box-sub">Active Index</text>

  <rect x="1672" y="138" width="90" height="48" rx="9" fill="#D8F0E8" stroke="#367B6A" stroke-width="1.5"/>
  <text x="1717" y="160" text-anchor="middle" class="box-title">Write MAR</text>
  <text x="1717" y="176" text-anchor="middle" class="box-sub">256-Bit</text>

  <path d="M 1122 162 L 1144 162" class="arrow-blue" marker-end="url(#ah-blue)"/>
  <path d="M 1266 162 L 1288 162" class="arrow-purple" marker-end="url(#ah-purple)"/>
  <path d="M 1434 162 L 1463 162" class="arrow-purple" marker-end="url(#ah-purple)"/>
  <path d="M 1501 162 L 1528 162" class="arrow-teal" marker-end="url(#ah-teal)"/>
  <path d="M 1646 162 L 1668 162" class="arrow-teal" marker-end="url(#ah-teal)"/>

  <!-- Stream 2: Strictly-Causal Mid-Layer OSLW -->
  <rect x="1008" y="246" width="772" height="168" rx="12" fill="#FFFFFF" stroke="#C5D8E8" stroke-width="1.3"/>
  <text x="1028" y="270" class="lane-label" fill="#3A6B8C">Stream 2 · Strictly-Causal Mid-Layer OSLW · L8 · L12 · L16</text>

  <rect x="1026" y="294" width="118" height="48" rx="9" fill="#EAE6F8" stroke="#6C62A6" stroke-width="1.5"/>
  <text x="1085" y="316" text-anchor="middle" class="box-title">N-Gram Keys</text>
  <text x="1085" y="332" text-anchor="middle" class="box-sub">Causal Width</text>

  <rect x="1172" y="294" width="132" height="48" rx="9" fill="#DCECF9" stroke="#4A7B9D" stroke-width="1.5"/>
  <text x="1238" y="316" text-anchor="middle" class="box-title">Hamming Bank</text>
  <text x="1238" y="332" text-anchor="middle" class="box-sub">Fetch c_new</text>

  <rect x="1332" y="294" width="138" height="48" rx="9" fill="#FCEAD7" stroke="#BA7648" stroke-width="1.5"/>
  <text x="1401" y="316" text-anchor="middle" class="box-title">Subspace Diff</text>
  <text x="1401" y="332" text-anchor="middle" class="box-sub">c_new − Qᵀh</text>

  <rect x="1498" y="294" width="122" height="48" rx="9" fill="#FCEAD7" stroke="#BA7648" stroke-width="1.5"/>
  <text x="1559" y="316" text-anchor="middle" class="box-title">Lift Basis Q</text>
  <text x="1559" y="332" text-anchor="middle" class="box-sub">Rank 256 SVD</text>

  <rect x="1648" y="294" width="114" height="48" rx="9" fill="#F5E4E8" stroke="#A65D72" stroke-width="1.6"/>
  <text x="1705" y="316" text-anchor="middle" class="box-title" fill="#6F3244">Masked Add</text>
  <text x="1705" y="332" text-anchor="middle" class="box-sub">Idle Exact 0</text>

  <text x="1401" y="384" text-anchor="middle" class="math-lbl">h′ = h + Q · c_new − Q · Qᵀh  ·  Exact 0.0 Passthrough on Idle Tokens</text>

  <path d="M 1144 318 L 1168 318" class="arrow-purple" marker-end="url(#ah-purple)"/>
  <path d="M 1304 318 L 1328 318" class="arrow-blue" marker-end="url(#ah-blue)"/>
  <path d="M 1470 318 L 1494 318" class="arrow-amber" marker-end="url(#ah-amber)"/>
  <path d="M 1620 318 L 1644 318" class="arrow-amber" marker-end="url(#ah-amber)"/>


  <!-- =================================================================== -->
  <!-- PANEL C: BOTTOM-RIGHT — DYADIC SEMIGROUP SCAN & HAMMING SLOT        -->
  <!-- =================================================================== -->
  <text x="1394" y="476" text-anchor="middle" class="title-main">C. Dyadic Semigroup Scan &amp; Associative Slot</text>

  <rect x="984" y="498" width="820" height="378" rx="16" fill="#F4FAF8" stroke="#B6DCD1" stroke-width="1.5"/>

  <!-- Input Register Strip r_t -->
  <rect x="1008" y="660" width="66" height="52" rx="9" fill="#FFFFFF" stroke="#367B6A" stroke-width="1.6"/>
  <text x="1041" y="684" text-anchor="middle" class="math-lbl">r_t</text>
  <text x="1041" y="702" text-anchor="middle" class="box-sub">352-d</text>

  <!-- UPPER PATH: O(log2 T) Dyadic Semigroup Scan -->
  <rect x="1102" y="518" width="564" height="164" rx="12" fill="#FFFFFF" stroke="#B8DCD1" stroke-width="1.3"/>
  <text x="1122" y="540" class="lane-label" fill="#2E6F5E">Dyadic Semigroup Scan · O log₂T Depth</text>

  <rect x="1122" y="576" width="124" height="48" rx="9" fill="#D8F0E8" stroke="#367B6A" stroke-width="1.5"/>
  <text x="1184" y="598" text-anchor="middle" class="box-title">Dyadic Shift</text>
  <text x="1184" y="614" text-anchor="middle" class="box-sub">Dilation 2^k</text>

  <!-- Concat Circle -->
  <circle cx="1282" cy="600" r="15" fill="#EEF2F6" stroke="#475569" stroke-width="1.6"/>
  <text x="1282" y="605" text-anchor="middle" class="op-txt">©</text>

  <!-- Monoid Compose Schmitt ALU -->
  <rect x="1328" y="572" width="152" height="56" rx="9" fill="#D8F0E8" stroke="#367B6A" stroke-width="1.6"/>
  <text x="1404" y="594" text-anchor="middle" class="box-title">Monoid ALU ×3</text>
  <text x="1404" y="612" text-anchor="middle" class="box-sub">Schmitt · Rail ±1</text>
  <path d="M 1456 616 L 1463 616 L 1468 604 L 1475 604" fill="none" stroke="#23574A" stroke-width="1.7" stroke-linecap="round"/>

  <rect x="1512" y="576" width="134" height="48" rx="9" fill="#D8F0E8" stroke="#367B6A" stroke-width="1.5"/>
  <text x="1579" y="598" text-anchor="middle" class="box-title">Masked Write</text>
  <text x="1579" y="614" text-anchor="middle" class="box-sub">Carry · State</text>

  <!-- Clean Upper Path Routing -->
  <path d="M 1074 676 L 1088 676 L 1088 600 L 1118 600" class="arrow-teal" marker-end="url(#ah-teal)"/>
  <path d="M 1088 600 L 1088 558 L 1282 558 L 1282 581" class="arrow-teal" marker-end="url(#ah-teal)"/>
  <path d="M 1246 600 L 1263 600" class="arrow-teal" marker-end="url(#ah-teal)"/>
  <path d="M 1297 600 L 1324 600" class="arrow-teal" marker-end="url(#ah-teal)"/>
  <path d="M 1480 600 L 1508 600" class="arrow-teal" marker-end="url(#ah-teal)"/>

  <!-- Dyadic Loop Arrow -->
  <path d="M 1579 624 L 1579 662 L 1184 662 L 1184 628" class="arrow-loop" marker-end="url(#ah-teal)"/>
  <text x="1384" y="655" text-anchor="middle" class="box-sub" fill="#2E6F5E">k = 0 ··· ⌈log₂T⌉ − 1  ·  10 Stages Cover 1024</text>

  <!-- LOWER PATH: Exact Integer-Hamming Associative Memory -->
  <rect x="1102" y="704" width="564" height="150" rx="12" fill="#FFFFFF" stroke="#BDD6E8" stroke-width="1.3"/>
  <text x="1122" y="728" class="lane-label" fill="#3A6B8C">Integer-Hamming Bipolar Memory Path</text>

  <rect x="1122" y="748" width="110" height="48" rx="9" fill="#DCECF9" stroke="#4A7B9D" stroke-width="1.5"/>
  <text x="1177" y="770" text-anchor="middle" class="box-title">Snap ±1</text>
  <text x="1177" y="786" text-anchor="middle" class="box-sub">Bipolar Query</text>

  <rect x="1262" y="744" width="152" height="56" rx="9" fill="#DCECF9" stroke="#4A7B9D" stroke-width="1.6"/>
  <text x="1338" y="766" text-anchor="middle" class="box-title">Integer-Hamming</text>
  <text x="1338" y="784" text-anchor="middle" class="box-sub">K_half ±0.5 · Exact ℤ</text>

  <!-- Active Index Mask Circle -->
  <circle cx="1450" cy="772" r="15" fill="#EEF2F6" stroke="#475569" stroke-width="1.6"/>
  <text x="1450" y="777" text-anchor="middle" class="op-txt">⊗</text>
  <text x="1450" y="832" text-anchor="middle" class="box-sub" fill="#475569">Active Index</text>
  <path d="M 1450 818 L 1450 791" class="arrow" marker-end="url(#ah)"/>

  <rect x="1496" y="744" width="150" height="56" rx="9" fill="#DCECF9" stroke="#4A7B9D" stroke-width="1.5"/>
  <text x="1571" y="766" text-anchor="middle" class="box-title">Unique Gate</text>
  <text x="1571" y="784" text-anchor="middle" class="box-sub">Single-Hit Value</text>

  <path d="M 1074 696 L 1088 696 L 1088 772 L 1118 772" class="arrow-blue" marker-end="url(#ah-blue)"/>
  <path d="M 1232 772 L 1258 772" class="arrow-blue" marker-end="url(#ah-blue)"/>
  <path d="M 1414 772 L 1431 772" class="arrow-blue" marker-end="url(#ah-blue)"/>
  <path d="M 1465 772 L 1492 772" class="arrow-blue" marker-end="url(#ah-blue)"/>

  <!-- Converge to CE Gate Output -->
  <rect x="1700" y="650" width="84" height="72" rx="11" fill="#F5E4E8" stroke="#A65D72" stroke-width="1.6" filter="url(#card-shadow)"/>
  <text x="1742" y="680" text-anchor="middle" class="box-title" fill="#6F3244">CE Gate</text>
  <text x="1742" y="702" text-anchor="middle" class="math-lbl">r_t′</text>

  <path d="M 1646 600 L 1742 600 L 1742 646" class="arrow-teal" marker-end="url(#ah-teal)"/>
  <path d="M 1646 772 L 1742 772 L 1742 726" class="arrow-blue" marker-end="url(#ah-blue)"/>


  <!-- =================================================================== -->
  <!-- BOTTOM LEGEND BAR                                                   -->
  <!-- =================================================================== -->
  <rect x="44" y="914" width="1760" height="42" rx="10" fill="#F8FAFC" stroke="#E2E8F0" stroke-width="1.2"/>
  <g transform="translate(76, 927)">
    <rect x="0" y="0" width="22" height="16" rx="4" fill="#DCECF9" stroke="#4A7B9D" stroke-width="1.3"/>
    <text x="30" y="13" class="legend-txt">Frozen Backbone Rail</text>

    <rect x="218" y="0" width="22" height="16" rx="4" fill="#FCEAD7" stroke="#BA7648" stroke-width="1.3"/>
    <text x="248" y="13" class="legend-txt">Interface Bridge</text>

    <rect x="404" y="0" width="22" height="16" rx="4" fill="#D8F0E8" stroke="#367B6A" stroke-width="1.3"/>
    <text x="434" y="13" class="legend-txt">Dyadic Hard Rail</text>

    <rect x="598" y="0" width="22" height="16" rx="4" fill="#EAE6F8" stroke="#6C62A6" stroke-width="1.3"/>
    <text x="628" y="13" class="legend-txt">0-Param v6.0 Upgrade</text>

    <rect x="822" y="0" width="22" height="16" rx="4" fill="#F5E4E8" stroke="#A65D72" stroke-width="1.3"/>
    <text x="852" y="13" class="legend-txt">Hardware CE Gate</text>

    <circle cx="1042" cy="8" r="9" fill="#EEF2F6" stroke="#475569" stroke-width="1.3"/>
    <text x="1042" y="12" text-anchor="middle" style="font-size:11px;font-weight:700;fill:#334155;">©</text>
    <text x="1059" y="13" class="legend-txt">Concat</text>

    <circle cx="1152" cy="8" r="9" fill="#EAE6F8" stroke="#6C62A6" stroke-width="1.3"/>
    <text x="1152" y="12" text-anchor="middle" style="font-size:11px;font-weight:700;fill:#3B3468;">⊙</text>
    <text x="1169" y="13" class="legend-txt">Hadamard / XOR</text>

    <circle cx="1322" cy="8" r="9" fill="#EEF2F6" stroke="#475569" stroke-width="1.3"/>
    <text x="1322" y="12" text-anchor="middle" style="font-size:11px;font-weight:700;fill:#334155;">⊗</text>
    <text x="1339" y="13" class="legend-txt">Active Index</text>

    <circle cx="1474" cy="8" r="9" fill="#FFFFFF" stroke="#475569" stroke-width="1.3"/>
    <text x="1474" y="12" text-anchor="middle" style="font-size:11px;font-weight:700;fill:#334155;">⊕</text>
    <text x="1491" y="13" class="legend-txt">Logit Bias Add</text>
  </g>
</svg>
'''


def main() -> None:
    visible_txt = re.sub(r"<[^>]+>", " ", SVG_BODY)
    visible_txt = re.sub(r"url\(#[^)]+\)", "", visible_txt)
    visible_txt = re.sub(r"translate\([^)]+\)", "", visible_txt)
    for bad in ("(", ")", "（", "）"):
        assert bad not in visible_txt, f"Found forbidden parenthesis {bad!r} in visible text!"

    svg_path = FIG_DIR / "fig0_neumann_v6_architecture.svg"
    png_path = FIG_DIR / "fig0_neumann_v6_architecture.png"
    svg_path.write_text(SVG_BODY, encoding="utf-8")

    tmp_root = Path(os.environ.get("TMP", tempfile.gettempdir()))
    tmp_root.mkdir(parents=True, exist_ok=True)
    html_tmp = tmp_root / "neumann_v6_arch_render.html"
    html_tmp.write_text(
        f"<!doctype html><html><head><meta charset='utf-8'><style>"
        f"html,body{{margin:0;padding:0;background:#fff;overflow:hidden;width:{W}px;height:{H}px;}}"
        f"</style></head><body>{SVG_BODY}</body></html>",
        encoding="utf-8",
    )

    chrome = next(
        (
            p
            for p in (
                "google-chrome",
                "chromium",
                "chromium-browser",
                r"C:\Program Files\Google\Chrome\Application\chrome.exe",
                r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
            )
            if Path(p).is_file() or shutil.which(p)
        ),
        None,
    )
    assert chrome is not None, "Chrome/Edge required to render crisp retina PNG"
    profile_dir = tmp_root / "chrome_svg_render_profile_v6"
    profile_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        chrome,
        "--headless=new",
        "--disable-gpu",
        "--hide-scrollbars",
        f"--user-data-dir={profile_dir}",
        f"--window-size={W},{H}",
        "--force-device-scale-factor=2",
        f"--screenshot={png_path}",
        html_tmp.as_uri(),
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    print(f"RENDERED OK:\n  SVG: {svg_path}\n  PNG: {png_path} ({png_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
