# Run with bundle exec ruby tools/dtco/check.rb <jekyll-destination>.
require 'nokogiri'
require 'json'
require 'date'
require 'yaml'
root = ARGV.fetch(0, '_site')
data = JSON.parse(File.read('_data/dtco.json')).fetch('articles')
posts = Dir['_posts/2026-4Q/2026-12-??-DTCO-??-*.md'].sort
abort 'Expected 23 article pairs' unless posts.length == 46
stats = Hash.new(0)
errors = []
section_orders = {}
posts.each do |file|
  name = File.basename(file, '.md')[11..]
  _, head, body = File.read(file).split(/^---\s*$/, 3)
  meta = YAML.safe_load(head, permitted_classes: [Time, Date])
  key = meta.fetch('dtco_id')
  content = File.read(File.join(root, 'posts', name, 'index.html'))
  doc = Nokogiri::HTML5(content)
  article = doc.at_css('article > .content') or abort name
  # A missing Markdown heading silently drops the section from a reader's TOC.
  structure = article.css('h2,section[data-dtco],figure.dtco-plate,details,table:not(.rouge-table)').map do |el|
    el['data-dtco'] || el.name
  end
  section_orders[key] ||= structure
  errors << "#{name} EN/KO section or example sequence differs" unless section_orders[key] == structure
  stats[:sections] += article.css('h2').size
  diagrams = data.fetch(key).fetch('diagrams')
  sequence = article.css('figure.dtco-plate figcaption strong').map { |s| s.text[/\d+/].to_i }
  errors << "#{name} figure sequence #{sequence}" unless sequence == (1..diagrams.length).to_a
  counts = {'figure.dtco-plate img[alt]:not([alt=""])'=>diagrams.length,
            'section[data-dtco]'=>body.scan('include dtco/experiment.html').length,'.dtco-notebook a'=>1,
            'details summary'=>body.scan('<details').length,
            '.table-wrapper table:not(.rouge-table)'=>body.scan(/^\|:?-+/).length}
  counts.each do |css,n|
    got = article.css(css).length
    errors << "#{name} #{css}: #{got} vs #{n}" unless got == n
    stats[css] += got
  end
  errors << "#{name} date/order" unless meta['date'].strftime('%F %R %z')=="2026-12-#{key} 09:00 +0900" && meta['series_order']==key.to_i
  list = doc.css('.series-toc a')
  errors << "#{name} toc" unless list.length==23 && list.each_with_index.all?{|a,i|a['lang']==meta['lang'] && a['href'].start_with?('/posts/DTCO-%02d-'%(i+1))}
  errors << "#{name} language pair" unless doc.css('a[hreflang]').any?{|a|a['hreflang']!=meta['lang'] && a['href'].include?("DTCO-#{key}-")}
  article.css('img[src],a[href]').each do |link|
    dest = link['src'] || link['href']
    next unless dest.start_with?('/')
    errors << "#{name} missing #{dest}" unless File.exist?(File.join(root,dest.split(/[?#]/).first))
  end
  raw=body.gsub(/^```.*?^```/m,'')
  raw.scan(/\$\$(.*?)\$\$|\$([^$\n]+)\$/m).each do |display,inline|
    literal = display ? "\\[#{display.strip}\\]" : "$#{inline}$"
    stats[:equations] += 1
    errors << "#{name} altered formula #{literal[0,75]}" unless article.text.gsub(/\s+/,'').include?(literal.gsub(/\s+/,''))
  end
end
puts stats.inspect
abort errors.join("\n") unless errors.empty?
