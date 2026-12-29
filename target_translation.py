"""Constrained Chinese-to-English target names.

Translations preserve the exact noun/attribute request. They do not infer,
verify attributes, expand unknown descriptions, or claim model support.
"""
from __future__ import annotations

# Natural English terms are deliberately routed through the same parser as
# an English user query. Narrow terms are not silently mapped to a broader
# native detector category.
_NAMES={
    '手机':'mobile phone','智能手机':'mobile phone','电话':'telephone','座机':'telephone',
    '计算器':'calculator','眼镜':'eyeglasses','太阳镜':'sunglasses','墨镜':'sunglasses',
    '鼠标':'computer mouse','键盘':'keyboard','耳机':'headphones or earphones','头戴式耳机':'headphones','入耳式耳机':'earphones',
    '遥控器':'remote control','手表':'wristwatch','腕表':'wristwatch','钥匙':'key','锁':'lock',
    '梳子':'hair comb','发梳':'hair comb','发刷':'hairbrush','吹风机':'hair dryer','吹風機':'hair dryer','電吹風':'hair dryer','橡皮':'eraser','橡皮擦':'eraser',
    '笔袋':'pencil case','文具盒':'pencil case','订书机':'stapler','地球仪':'globe',
    '平板电脑':'tablet','笔记本电脑':'laptop','电脑':'computer','台式电脑':'desktop computer',
    '显示器':'computer monitor','电视':'television','电脑主机':'computer tower','路由器':'router',
    '充电器':'charger','充电宝':'power bank','插线板':'power strip','插座':'power outlet',
    '电线':'cable','数据线':'data cable','打印机':'printer','投影仪':'projector',
    '相机':'camera','照相机':'camera','摄像头':'camera','三脚架':'tripod',
    '音箱':'speaker','麦克风':'microphone','电池':'battery','硬盘':'hard drive',
    '笔':'pen or pencil','圆珠笔':'ballpoint pen','钢笔':'fountain pen','铅笔':'pencil',
    '马克笔':'marker','记号笔':'marker','书':'book','书本':'book','笔记本':'notebook',
    '纸':'paper','便签':'sticky note','文件夹':'folder','剪刀':'scissors','直尺':'ruler',
    '卷尺':'tape measure','胶带':'tape','胶水':'glue','回形针':'paper clip',
    '尺子':'ruler','背包':'backpack','书包':'backpack','手提包':'handbag',
    '钱包':'wallet','行李箱':'luggage','雨伞':'umbrella','帽子':'hat','头盔':'helmet',
    '手套':'gloves','鞋':'shoe','运动鞋':'sneakers','拖鞋':'slippers','靴子':'boots',
    '衣服':'clothing','衬衫':'shirt','裤子':'pants','领带':'tie','腰带':'belt',
    '手链':'bracelet','项链':'necklace','戒指':'ring','口罩':'mask',
    '门':'door','房门':'door','窗户':'window','窗帘':'curtain','椅子':'chair',
    '沙发':'couch','凳子':'stool','床':'bed','枕头':'pillow','桌子':'table',
    '书桌':'desk','办公桌':'desk','餐桌':'dining table','茶几':'coffee table',
    '柜子':'cabinet','书架':'bookshelf','床头柜':'nightstand','衣架':'hanger',
    '台灯':'desk lamp','灯':'lamp','吊灯':'ceiling lamp','灯笼':'lantern',
    '镜子':'mirror','画框':'picture frame','钟':'clock','闹钟':'alarm clock',
    '冰箱':'refrigerator','空调':'air conditioner','电风扇':'fan','风扇':'fan',
    '洗衣机':'washing machine','烤箱':'oven','微波炉':'microwave','电磁炉':'induction cooker',
    '燃气灶':'gas stove','抽油烟机':'range hood','咖啡机':'coffee machine',
    '水壶':'kettle','热水壶':'kettle','茶壶':'tea pot','搅拌机':'blender','烤面包机':'toaster',
    '锅':'pot','平底锅':'frying pan','碗':'bowl','盘子':'plate','杯子':'cup',
    '水杯':'cup','玻璃杯':'glass cup','酒杯':'wine glass','水瓶':'bottle','瓶子':'bottle','筷子':'chopsticks',
    '叉子':'fork','勺子':'spoon','砧板':'cutting board','水龙头':'faucet','水槽':'sink',
    '垃圾桶':'trash can','扫把':'broom','拖把':'mop','吸尘器':'vacuum cleaner',
    '毛巾':'towel','纸巾':'tissue','卫生纸':'toilet paper','牙刷':'toothbrush',
    '牙膏':'toothpaste','肥皂':'soap','洗手液':'hand soap','洗发水':'shampoo',
    '马桶':'toilet','浴缸':'bathtub','花洒':'showerhead','化妆品':'cosmetics',
    '储物盒':'storage box','水桶':'bucket','篮子':'basket','地毯':'carpet',
    '盆栽':'potted plant','花':'flower','花瓶':'vase','蜡烛':'candle',
    '毛绒玩具':'stuffed toy','玩具熊':'teddy bear','气球':'balloon','足球':'soccer ball',
    '篮球':'basketball','排球':'volleyball','网球':'tennis ball','羽毛球':'shuttlecock',
    '乒乓球':'table tennis ball','乒乓球拍':'table tennis racket','网球拍':'tennis racket',
    '自行车':'bicycle','摩托车':'motorcycle','滑板':'skateboard','汽车':'car',
    '公交车':'bus','卡车':'truck','火车':'train','飞机':'airplane',
    '吉他':'guitar','钢琴':'piano','小提琴':'violin','鼓':'drum','长笛':'flute',
    '狗':'dog','猫':'cat','鸟':'bird','兔子':'rabbit','鱼':'fish','乌龟':'turtle',
    '苹果':'apple','香蕉':'banana','橙子':'orange','柠檬':'lemon','西瓜':'watermelon',
    '草莓':'strawberry','葡萄':'grape','菠萝':'pineapple','芒果':'mango','桃子':'peach',
    '梨':'pear','番茄':'tomato','西红柿':'tomato','胡萝卜':'carrot','土豆':'potato',
    '鸡蛋':'egg','面包':'bread','蛋糕':'cake','披萨':'pizza','汉堡':'hamburger',
    '三明治':'sandwich','饼干':'cookies','冰淇淋':'ice cream','薯条':'french fries',
    # Common Traditional forms as exact alternatives, not fuzzy matching.
    '手機':'mobile phone','眼鏡':'eyeglasses','電腦':'computer','鍵盤':'keyboard',
    '滑鼠':'computer mouse','遙控器':'remote control',
    '計算器':'calculator','鑰匙':'key','訂書機':'stapler','筆袋':'pencil case',
    '地球儀':'globe','平板電腦':'tablet','筆記型電腦':'laptop',
    '電視':'television','顯示器':'computer monitor','耳機':'headphones or earphones',
    '電風扇':'fan','電線':'cable','書包':'backpack','門':'door','窗戶':'window',
    '馬桶':'toilet','水龍頭':'faucet','鏡子':'mirror',
}
_COLORS={
    '黑色':'black','白色':'white','红色':'red','紅色':'red','蓝色':'blue','藍色':'blue',
    '绿色':'green','綠色':'green','黄色':'yellow','黃色':'yellow','橙色':'orange',
    '紫色':'purple','粉色':'pink','粉红色':'pink','粉紅色':'pink','灰色':'gray',
    '棕色':'brown','褐色':'brown','银色':'silver','銀色':'silver','金色':'gold',
}

def translate_target(value:str)->str|None:
    """Exact known name or one explicit color adjective plus a known noun."""
    if value in _NAMES:return _NAMES[value]
    for zh,en in _COLORS.items():
        if not value.startswith(zh):continue
        noun=value[len(zh):]
        if noun.startswith('的'):noun=noun[1:]
        noun=noun.strip()
        if noun in _NAMES:
            name=_NAMES[noun]
            return ' or '.join(f'{en} {part}' for part in name.split(' or '))
    return None
