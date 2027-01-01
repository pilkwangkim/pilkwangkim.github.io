# Run with bundle exec ruby tools/dtco/check.rb <jekyll-destination>.
require 'nokogiri'
require 'json'
require 'date'
require 'yaml'
root = ARGV.fetch(0, '_site')
data = JSON.parse(File.read('_data/dtco.json')).fetch('articles')
posts = Dir['_posts/2026-4Q/2026-12-??-DTCO-??-*.md'].sort
abort 'Expected 7 article pairs' unless posts.length == 14
publication_dates = %w[2026-11-17 2026-11-22 2026-11-26 2026-11-30 2026-12-05 2026-12-07 2026-12-10]
stats = Hash.new(0)
errors = []
section_orders = {}
units_by_lang = Hash.new { |h,k| h[k] = [] }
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
  units = meta.fetch('dtco_units').map { |slug| slug[0,2] }
  units_by_lang[meta['lang']].concat(units)
  errors << "#{name} wrong chapters" unless article.css('h2').map { |h| h['id'] } == units.map { |u| "unit-#{u}" }
  errors << "#{name} duplicate IDs" unless article.css('[id]').map { |e| e['id'] }.tally.values.all?(1)
  expected_labs = data.keys.select { |lab| units.include?(lab[0,2]) }.sort
  errors << "#{name} experiment order" unless article.css('[data-dtco]').map { |s| s['data-dtco'] } == expected_labs
  meta.fetch('dtco_units').each do |slug|
    legacy = "DTCO-#{slug}#{meta['lang']=='ko' ? '-KR' : ''}"
    page = File.read(File.join(root, 'posts', legacy, 'index.html'))
    errors << "#{legacy} redirect" unless page.include?("/posts/#{name}/#unit-#{slug[0,2]}")
  end
  diagrams = units.flat_map { |id| data.fetch(id).fetch('diagrams') }
  sequence = article.css('figure.dtco-plate figcaption strong').map { |s| s.text[/\d+/].to_i }
  errors << "#{name} figure sequence #{sequence}" unless sequence == (1..diagrams.length).to_a
  counts = {'figure.dtco-plate img[alt]:not([alt=""])'=>diagrams.length,
            'section[data-dtco]'=>body.scan('include dtco/experiment.html').length,'a.dtco-notebook'=>units.size,
            'details summary'=>body.scan('<details').length,
            '.table-wrapper table:not(.rouge-table)'=>body.scan(/^\|[ \t]*:?-{2,}/).length}
  counts.each do |css,n|
    got = article.css(css).length
    errors << "#{name} #{css}: #{got} vs #{n}" unless got == n
    stats[css] += got
  end
  expected_date = publication_dates.fetch(key.to_i - 1)
  errors << "#{name} date/order" unless meta['date'].strftime('%F %R %z')=="#{expected_date} 09:00 +0900" && meta['series_order']==key.to_i
  list = doc.css('.series-toc a')
  errors << "#{name} toc" unless list.length==7 && list.each_with_index.all?{|a,i|a['lang']==meta['lang'] && a['href'].start_with?('/posts/DTCO-%02d-'%(i+1))}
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
%w[en ko].each { |l| errors << "#{l} units" unless units_by_lang[l] == ('01'..'23').to_a }
puts stats.inspect
abort errors.join("\n") unless errors.empty?
