const figure = document.querySelector('#model-diagram');
if (figure) {
  window.addEventListener('message', event => {
    if (event.origin !== location.origin || event.source !== figure.contentWindow) return;
    const height = event.data?.height;
    if (event.data?.type === 'diagram-size' && Number.isInteger(height) && height > 0) {
      figure.style.height = height + 'px';
    }
  });

  for (const link of document.querySelectorAll('[data-diagram-model]')) {
    link.addEventListener('click', event => {
      if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
      event.preventDefault();
      const target = new URL(link.href);
      target.searchParams.set('embed', '1');
      figure.src = target;
      document.querySelector('#architecture').scrollIntoView();
    });
  }
}
for (const table of document.querySelectorAll('article table')) {
  const scroller = document.createElement('div');
  scroller.className = 'table-scroll';
  scroller.tabIndex = 0;
  scroller.setAttribute('role', 'region');
  scroller.setAttribute('aria-label', '可横向滚动的表格');
  table.replaceWith(scroller);
  scroller.append(table);
}
const links = [...document.querySelectorAll('.sidebar a')];
function updateContents() {
  const current = links.filter(link => document.querySelector(link.hash)?.getBoundingClientRect().top <= 105).at(-1);
  for (const link of links) {
    if (link === current) link.setAttribute('aria-current', 'location');
    else link.removeAttribute('aria-current');
  }
}
window.addEventListener('scroll', updateContents, {passive: true});
updateContents();
