window.MathJax = {
  tex: {
    inlineMath: [["\\(", "\\)"]],
    displayMath: [["\\[", "\\]"]],
    processEscapes: true,
    processEnvironments: true,
  },
  options: {
    ignoreHtmlClass: ".*|",
    processHtmlClass: "arithmatex",
  },
  loader: {
    paths: { font: "https://cdn.jsdelivr.net/npm/@mathjax" },
    load: ["[font]/mathjax-pagella-font"],
  },
};
