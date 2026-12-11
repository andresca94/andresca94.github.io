---
layout: default
title: "AI Security, Safety & Product Engineering"
---

<div class="portfolio-shell">
<div class="portfolio-intro">
  <p class="section-kicker"><span aria-hidden="true">◈</span> CYBERSECURITY / AI ASSURANCE</p>
  <h2>Build capable AI.<br><span>Make trust verifiable.</span></h2>
  <p class="intro-copy">AI security, safety and model validation, grounded in hands-on product engineering. Explore the systems, controls and evaluations behind the work.</p>
  <div class="intro-domains" aria-label="Areas of practice"><span>Secure agents</span><span>Adversarial evaluation</span><span>Responsible AI</span><span>Product delivery</span></div>
</div>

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

  <div class="portfolio-closing"><p class="section-kicker">ENGINEERING WITH ACCOUNTABILITY</p><p>My work connects threat modeling, evaluation and human oversight with the systems people actually use. From agent permissions to biometric verification and generative media, I focus on the behavior we can test and the evidence we can inspect.</p><a class="contact-link" href="https://www.linkedin.com/in/andresca94/">Connect on LinkedIn <span aria-hidden="true">↗</span></a></div>
</div>

{% if site.github.build_revision %}
  {% assign portfolio_asset_version = site.github.build_revision %}
{% else %}
  {% assign portfolio_asset_version = site.time | date: "%s" %}
{% endif %}

<script src="{{ '/assets/js/portfolio.js' | relative_url }}?v={{ portfolio_asset_version }}"></script>
