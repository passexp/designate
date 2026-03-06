window.MathJax = {
  tex: {
    inlineMath: [["\\(", "\\)"], ["$", "$"]],
    displayMath: [["\\[", "\\]"], ["$$", "$$"]],
    processEscapes: true,
    processEnvironments: true,
  },
  options: {
    ignoreHtmlClass: ".*|",
    processHtmlClass: "arithmatex|jp-RenderedHTMLCommon",
  },
  output: {
    font: "mathjax-pagella",
  },
  startup: {
    ready() {
      // Remove MathJax v2 config scripts injected by nbconvert (via
      // mkdocs-jupyter) before MathJax v4 processes the page.  MathJax v4
      // throws when it encounters these legacy blocks, which prevents
      // typesetting of notebook pages.
      document
        .querySelectorAll('script[type="text/x-mathjax-config"]')
        .forEach((el) => el.remove());
      MathJax.startup.defaultReady();
    },
  },
};
