# frozen_string_literal: true

module Jekyll
  # Former articles now live at chapter anchors. Keep old shared links and lab bookmarks.
  class DtcoRedirects < Generator
    safe true
    def generate(site)
      site.posts.docs.each do |post|
        next unless post.data['series'] == 'dtco-from-scratch'

        Array(post.data['dtco_units']).each do |unit|
          id = unit.split('-').first
          suffix = post.data['lang'] == 'ko' ? '-KR' : ''
          dir = "posts/DTCO-#{unit}#{suffix}"
          page = PageWithoutAFile.new(site, site.source, dir, 'index.html')
          page.data.merge!('layout' => nil, 'sitemap' => false, 'permalink' => "/#{dir}/",
                           'target' => post.url, 'unit' => id, 'lang' => post.data['lang'],
                           'title' => post.data['title'])
          page.content = '{% include dtco/redirect.html %}'
          site.pages << page
        end
      end
    end
  end
end
