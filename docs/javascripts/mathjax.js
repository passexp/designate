window.MathJax = {
  tex: {
    inlineMath: [["\\(", "\\)"], ["$", "$"]],
    displayMath: [["\\[", "\\]"], ["$$", "$$"]],
    processEscapes: true,
    processEnvironments: true,
  },
  options: {
    // ".+" instead of the usual ".*|" so the pattern does NOT match elements
    // with an empty/missing class attribute.  MathJax recalculates its ignore
    // state at every element: `ignore = (ignore || ignoreRe.exec(cls)) && !processRe.exec(cls)`.
    // With ".*|" the regex matches the empty string, so classless children
    // (e.g. <p>, <li>) inside a processHtmlClass container like
    // jp-RenderedHTMLCommon get re-ignored and their math is never typeset.
    // ".+" still matches any element that has at least one class (i.e. almost
    // everything), but classless elements simply inherit the parent's state.
    ignoreHtmlClass: ".+",
    processHtmlClass: "arithmatex|jp-RenderedHTMLCommon",
  },
  output: {
    font: "mathjax-pagella",
  },
  startup: {
    ready() {
      // Remove MathJax v2 config scripts injected by nbconvert (via
      // mkdocs-jupyter) so they don't interfere with MathJax v4.
      document
        .querySelectorAll('script[type="text/x-mathjax-config"]')
        .forEach((el) => el.remove());
      MathJax.startup.defaultReady();
    },
  },
};
