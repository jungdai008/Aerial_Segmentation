from pathlib import Path
import base64, hashlib, io, json, math, re

import numpy as np
from PIL import Image
from flask import request, jsonify, Response
import folium
from playwright.sync_api import sync_playwright

from src import config as cfg
from predict import detect_drone

SAMPLE = '4a343ecfb3829a091c877c32f7c67a5cceaeb60f2c864ea4393fac9ba10e4ed8'
# Source at 960 x 640 -> Esri World Imagery, 4 x 4 XYZ tiles at z19,
# upper-left tile (271799,185170), mosaic displayed at 640 x 640.
CONTROL = np.array([
    [554,158,339,202],[833,223,461,250],[833,160,474,221],[573,303,348,273],
    [562,396,332,319],[739,372,420,322],[492,464,286,342],[294,278,214,235],
    [316,311,219,255],[292,448,189,323],[457,276,287,259],[350,457,222,335],
    [526,479,304,349],[612,537,337,395],[744,473,408,372],[588,285,343,264],
    [759,321,420,298]],float)
CORNERS = np.array([[0,0],[1,0],[1,1],[0,1]],float)

def homography(src,dst):
    rows = []
    for (x,y),(u,v) in zip(src,dst):
        rows.extend([[x,y,1,0,0,0,-u*x,-u*y],[0,0,0,x,y,1,-v*x,-v*y]])
    h = np.linalg.lstsq(rows,dst.flatten(),rcond=None)[0]
    return np.r_[h,1].reshape(3,3)

def project(h,xy):
    uv = np.c_[xy,np.ones(len(xy))] @ h.T
    return uv[:,:2]/uv[:,2:]

def dms(values,ref):
    return sum(float(a)/60**i for i,a in enumerate(values))*(-1 if ref in ('S','W') else 1)

def footprint(im,digest,params):
    exif = im.getexif()
    gps = exif.get_ifd(34853)
    if not all(k in gps for k in (1,2,3,4)):
        return dict(error='GPS coordinates are missing.')
    lat,lon = dms(gps[2],gps[1]),dms(gps[4],gps[3])
    if not (-85 < lat < 85 and -180 <= lon <= 180):
        raise ValueError('Invalid or unsupported GPS position')
    if exif.get(274,1) != 1:
        raise ValueError('Use a photo stored upright with camera angles in the same orientation.')
    info = dict(camera=[lat,lon])
    xml = im.info.get('xmp',b'').decode('utf8','ignore')
    def tag(name,default=None):
        match = re.search(r':'+name+r'="([-+.0-9]+)"',xml)
        return float(match[1]) if match else default
    if digest == SAMPLE and not params:
        h = homography(CONTROL[:,:2]/[960,640],CONTROL[:,2:])
        pixels = project(h,CORNERS)*1.6 + np.array([271799,185170])*256
        xy = pixels/(256*2**19)
        ll = [[math.degrees(math.atan(math.sinh(math.pi*(1-2*y)))),360*x-180] for x,y in xy]
        return dict(info,corners=ll,method='17 manual reference points')
    height = params.get('height',tag('RelativeAltitude'))
    yaw = params.get('yaw',tag('GimbalYawDegree',tag('Yaw')))
    focal = params.get('focal35',exif.get_ifd(34665).get(41989))
    if None in (height,yaw,focal):
        return dict(info,error='Provide height above ground (m), yaw (degrees) and focal35 (mm).')
    height,yaw,focal = map(float,(height,yaw,focal))
    pitch = float(params.get('pitch',tag('Pitch',90+tag('GimbalPitchDegree',-90))))
    roll = float(params.get('roll',tag('Roll',tag('GimbalRollDegree',0))))
    if not all(map(math.isfinite,(height,yaw,focal,pitch,roll))) or min(height,focal)<=0:
        raise ValueError('Invalid camera parameters')
    r,p,a = map(math.radians,(roll,pitch,yaw))
    c,s = math.cos,math.sin
    # Right, image-up, down. Tilt before applying compass heading.
    rotation = (np.array([[c(a),s(a),0],[-s(a),c(a),0],[0,0,1]]) @
                np.array([[1,0,0],[0,c(p),s(p)],[0,-s(p),c(p)]]) @
                np.array([[c(r),0,s(r)],[0,1,0],[-s(r),0,c(r)]]))
    sensor = np.array(im.size)*math.hypot(36,24)/math.hypot(*im.size)
    rays = np.c_[(CORNERS-.5)*sensor*[1,-1],np.full(4,focal)] @ rotation.T
    if min(rays[:,2]) <= .01:
        raise ValueError('Camera footprint reaches the horizon')
    offsets = rays[:,:2]*height/rays[:,2:]
    ll = [[lat+math.degrees(n/6378137),lon+math.degrees(e/6378137)/c(math.radians(lat))]
          for e,n in offsets]
    return dict(info,corners=ll,method='Flat ground estimate',height=height)

def rectify(im,corners):
    """North-up RGBA image and Leaflet bounds for a local footprint."""
    xy = np.array(corners)[:,::-1]*[1,-1]
    low,high = xy.min(0),xy.max(0)
    dst = (xy-low)/(high-low)*1400
    h = homography(dst,CORNERS*im.size)
    warped = im.convert('RGBA').transform((1400,1400),Image.Transform.PERSPECTIVE,
                                          h.flatten()[:8],Image.Resampling.BILINEAR)
    return warped,[[-high[1],low[0]],[-low[1],high[0]]]

def make_map(im,rows,location):
    preview = im.convert('RGB')
    preview.thumbnail((1800,1800))
    colors = ['#ffc442','#ff675c','#60caff','#17e6dc','#a5e661','#ed92ff']
    warped,bounds = rectify(preview,location['corners'])
    out = io.BytesIO()
    warped.save(out,format='PNG')
    uri = 'data:image/png;base64,'+base64.b64encode(out.getvalue()).decode()
    m = folium.Map(location=location['camera'],tiles=None,max_zoom=22)
    folium.TileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
                     name='Satellite',attr='Esri, Maxar, Earthstar Geographics and the GIS User Community',
                     max_native_zoom=19,max_zoom=22).add_to(m)
    folium.raster_layers.ImageOverlay(uri,bounds=bounds,opacity=.8,name='Drone photograph').add_to(m)
    # Project rectangle corners with the same homography used by the raster.
    transform = homography(CORNERS,np.asarray(location['corners']))
    groups = [folium.FeatureGroup(name='Scores below 0.65',show=False).add_to(m),
              folium.FeatureGroup(name='Scores at least 0.65',show=True).add_to(m)]
    for row in rows:
        l,t,r,b = np.array(row['bbox']) / np.tile(im.size,2)
        points = project(transform,np.array([[l,t],[r,t],[r,b],[l,b]]))
        # color = colors[cfg['classes'].index(row['label'])]
        color = colors[cfg.CLASS_NAMES.index(row['label'])]
        label = f"{row['label']} {row['confidence']:.1%}"
        folium.Polygon(points.tolist(),color=color,weight=2,fill=True,fill_opacity=.08,
                       tooltip=label).add_to(groups[int(row['confidence']>=.65)])
    folium.CircleMarker(location['camera'],radius=5,color='white',fill=True,fill_color='black',
                        tooltip='EXIF camera position').add_to(m)
    folium.LayerControl(collapsed=False).add_to(m)
    m.fit_bounds(bounds)
    return m.get_root().render()


def map_image():
    data = request.get_json()
    if not data or not data.get('image_path'):
        return jsonify(error='Image path is required.'), 400

    image_path = Path('Drone Images Test') / data['image_path']
    print(image_path)
    if not image_path.exists():
        return jsonify(error='Image not found.'), 404

    try:
        im = Image.open(image_path)
        im.load()
        digest = hashlib.sha256(image_path.read_bytes()).hexdigest()
        location = footprint(im, digest, {})

        if 'error' in location:
            return jsonify(location), 422

        rows = detect_drone(im)
        html = make_map(im, rows, location)

        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page(
                viewport={'width': 1400, 'height': 900}
            )
            page.set_content(html, wait_until='networkidle', timeout=30000)
            page.wait_for_timeout(3000)
            png = page.screenshot(full_page=True)
            browser.close()

        return Response(png, mimetype='image/png')

    except Exception as exc:
        return jsonify(error=str(exc)), 500



