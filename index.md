---
title: "AI Engineer & Sales Engineer"
---

<div class="portfolio-shell">
  <div class="portfolio-controls" data-portfolio-controls></div>
  <div class="portfolio-subfilters" data-portfolio-subfilters></div>

  <div class="portfolio-context">
    <div>
      <p class="portfolio-context-title" data-portfolio-context-title></p>
      <p class="portfolio-context-copy" data-portfolio-context-copy></p>
    </div>
    <p class="portfolio-count" data-portfolio-count></p>
  </div>

  <div class="projects-grid" data-projects-grid></div>

  <div class="portfolio-closing">
    <p>
      I am most energized by work that sits between customer problems and product delivery: discovering operational needs, demonstrating credible solutions, and building the data, backend, and AI systems behind them. This portfolio brings together platforms I have sold, developed, or helped bring to market across field operations, automation, analytics, and applied AI.
    </p>
  </div>
</div>

{% if site.github.build_revision %}
  {% assign portfolio_asset_version = site.github.build_revision %}
{% else %}
  {% assign portfolio_asset_version = site.time | date: "%s" %}
{% endif %}

<script src="{{ '/assets/js/portfolio.js' | relative_url }}?v={{ portfolio_asset_version }}"></script>
