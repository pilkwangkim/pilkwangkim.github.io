#!/usr/bin/env ruby
# frozen_string_literal: true

# Read-only comparison of a working copy or English source with its Korean edit.
require 'date'
require 'yaml'

abort 'Usage: ruby compare.rb BEFORE.md AFTER.md' unless ARGV.size == 2

# Match a whole span before looking for numbers inside it. Keep line breaks
# inside code and display math. Match the forms used by the blog, not all Markdown.
SPANS = {
  code: /^ {0,3}(?:```[^\n]*\n.*?^ {0,3}```|~~~[^\n]*\n.*?^ {0,3}~~~)[ \t]*$|``[^\n]+?``|`[^`\n]+`/m,
  math: /(?<!\\)\$\$.*?(?<!\\)\$\$|(?<![\\$])\$(?![\s$])[^\n$]*?(?<![\\\s])\$|\\\(.*?\\\)|\\\[.*?\\\]/m,
  link: /\]\((?:[^()\n]|\([^()\n]*\))+\)|\b(?:href|src|srcset|id)=(?:"[^"]*"|'[^']*')|^\[[^\]\n]+\]:[ \t]+\S+/,
  liquid: /\{%.*?%\}|\{\{.*?\}\}/m,
  attributes: /\{:[^}\n]*\}/,
  number: /(?<![A-Za-z0-9_])[+\-−]?(?:\d+(?:,\d{3})*(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?(?:[ \t]*(?:%|°C|[kMGT]?Hz|[mµμnk]?eV|[cfpnumµμk]?m|[fpnumµμ]?s|[mµμk]?[VAW]|[KMGT]?B)(?![a-zA-Z]))?/
}.freeze
TOKEN = Regexp.union(SPANS.map { |name, re| /(?<#{name}>#{re})/ })

def inventory(path, target: false)
  body = File.read(path, encoding: 'UTF-8').gsub("\r\n", "\n")
  items = Hash.new { |hash, key| hash[key] = [] }
  if (header = body.match(/\A---\n(.*?)^---[ \t]*\n/m))
    data = YAML.safe_load(header[1], permitted_classes: [Time, Date])
    body = body[header.end(0)..]
    %w[title description].each { |key| body << "\n" << data.delete(key).to_s }
    if data['image'].is_a?(Hash)
      body << "\n" << data['image'].delete('alt').to_s
    end
    language = data.delete('lang')
    items[:language] << "lang=#{language.inspect} (expected ko)" if target && language != 'ko'
    data.sort.each { |key, value| items[:metadata] << "#{key}=#{value.inspect}" }
  end
  body.scan(TOKEN) do
    match = Regexp.last_match
    kind = SPANS.keys.find { |key| match[key] }
    items[kind] << match[0]
  end
  items
end

before = inventory(ARGV.first)
after = inventory(ARGV.last, target: true)
changes = (before.keys | after.keys).reject { |kind| before[kind] == after[kind] }
changes.each do |kind|
  left, right = before[kind], after[kind]
  a, b = left.tally, right.tally
  if a == b
    i = left.each_index.find { |j| left[j] != right[j] }
    puts "#{kind} order changed at item #{i + 1}: #{left[i][0, 80].inspect} → #{right[i][0, 80].inspect}"
    next
  end
  tokens = (a.keys | b.keys).reject { |token| a[token] == b[token] }
  puts "#{kind} (#{tokens.length} differences)"
  tokens.first(6).each do |token|
    puts "  #{a.fetch(token, 0)} → #{b.fetch(token, 0)}  #{token[0, 120].inspect}"
  end
end
exit 1 unless changes.empty?

puts 'No differences in the protected items checked.'
