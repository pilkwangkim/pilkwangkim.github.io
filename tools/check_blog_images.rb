#!/usr/bin/env ruby
# frozen_string_literal: true

# Run after Jekyll. An unreferenced image is a review candidate, never an instruction to delete.
require 'base64'
require 'digest'
require 'json'
require 'nokogiri'
require 'optparse'
require 'set'
require 'uri'
require 'yaml'

root = File.expand_path('..', __dir__)
site = File.join(root, '_site')
report = nil
OptionParser.new do |parser|
  parser.banner = 'Usage: bundle exec ruby tools/check_blog_images.rb [--site DIR] [--report FILE]'
  parser.on('--site DIR') { |path| site = File.expand_path(path) }
  parser.on('--report FILE') { |path| report = File.expand_path(path) }
end.parse!
abort "Build the site first (no index.html under #{site})" unless File.file?(File.join(site, 'index.html'))

SITE_HOST = URI.parse(YAML.safe_load_file(File.join(root, '_config.yml'), aliases: true).fetch('url')).host
IMAGE_EXT = /\.(?:avif|gif|ico|jpe?g|png|svg|webp)/i
images = Dir.glob('assets/img/**/*', base: root).grep(/#{IMAGE_EXT}\z/).to_set
references = Hash.new { |h, k| h[k] = Set.new }
errors = Set.new

def local_image(url)
  return unless url&.include?('assets/img/')

  host = url[%r{\A(?:https?:)?//([^/:?#]+)}i, 1]
  return if host && !host.casecmp?(SITE_HOST)

  path = URI::DEFAULT_PARSER.unescape(url.split(/[?#]/, 2).first)
  path[%r{(?:\A|/)(assets/img/.+#{IMAGE_EXT})\z}, 1]
end

# Use URL attributes, so example paths in code blocks are not mistaken for live links.
Dir.glob('**/*.html', base: site).each do |page|
  doc = Nokogiri::HTML5(File.read(File.join(site, page)))
  doc.css('[src], [srcset], [href], [poster], meta[content]').each do |node|
    urls = %w[src href poster content].filter_map { |key| node[key] }
    urls.concat(node['srcset'].split(',').map { |item| item.split.first }) if node['srcset']
    urls.each do |url|
      path = local_image(url)
      references[path] << page if path
    end
  end
end

manifest = 'assets/img/favicons/site.webmanifest'
manifest_path = File.join(site, manifest)
abort "Missing #{manifest}" unless File.file?(manifest_path)
JSON.parse(File.read(manifest_path)).fetch('icons').each do |icon|
  path = local_image(icon.fetch('src'))
  if path
    references[path] << manifest
  else
    errors << "Check icon path #{icon['src']} in #{manifest}"
  end
end

# Some exercises choose the desktop/mobile drawing at runtime.
def image_literals(file)
  urls = File.read(file).scan(%r{(?:(?:https?:)?//[^\s"'()<>]*?/)?assets/img/[\w.%/-]+?#{IMAGE_EXT}\b}i)
  urls.filter_map { |url| local_image(url) }
end

Dir.glob('_data/article_labs_*.yml', base: root).each do |file|
  image_literals(File.join(root, file)).each { |path| references[path] << file }
end
Dir.glob(%w[assets/data/**/*.json assets/js/**/*.js assets/css/**/*.css], base: site).each do |file|
  image_literals(File.join(site, file)).each { |path| references[path] << file }
end
references.each do |path, sources|
  next if File.file?(File.join(site, path)) && images.include?(path)

  errors << "Missing #{path} (#{sources.first})"
end

# Embedded notebook pictures have no file URLs. Match their bytes to the local originals.
embedded = Set.new
Dir.glob(File.join(root, 'assets/notebooks/**/*.ipynb')).each do |notebook|
  JSON.parse(File.read(notebook)).fetch('cells').each do |cell|
    attachments = cell.fetch('attachments', {}).values
    outputs = cell.fetch('outputs', []).filter_map { |out| out['data'] }
    (attachments + outputs).each do |data|
      data.each do |mime, payload|
        next unless %w[image/png image/jpeg image/webp].include?(mime)

        embedded << Digest::SHA256.hexdigest(Base64.decode64(Array(payload).join))
      end
    end
  end
end

# Keep sources from generators and unpublished posts, plus alternate exports of published figures.
source = Set.new
Dir.glob(%w[_posts/**/*.md tools/**/*.py], base: root).each do |file|
  source.merge(image_literals(File.join(root, file)))
end
web = references.keys.to_set
stems = web.map { |path| path.delete_suffix(File.extname(path)) }.to_set
groups = images.sort.group_by do |path|
  if web.include?(path)
    'web'
  elsif embedded.include?(Digest::SHA256.file(File.join(root, path)).hexdigest)
    'notebook'
  elsif source.include?(path)
    'source'
  elsif stems.include?(path.delete_suffix(File.extname(path)))
    'alternate_format'
  else
    'review'
  end
end
puts "#{images.size} images  " + groups.map { |key, files| "#{key}=#{files.size}" }.join('  ')
groups.fetch('review', []).each { |path| puts "Review  #{path}" }
File.write(report, JSON.pretty_generate(groups) + "\n") if report
abort errors.to_a.sort.join("\n") unless errors.empty?
