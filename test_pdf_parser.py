# coding=utf-8
"""
测试 PDF 解析功能
"""
import fitz

# 测试 PDF 文件路径
pdf_path = "三所&投资者适当性&账户管理/三所交易规则/上海证券交易所/股票质押式回购交易及登记结算业务办法（2025年3月修订）.pdf"

def test_pdf_parser():
    print(f"测试 PDF 解析: {pdf_path}")
    
    try:
        # 打开 PDF 文件
        doc = fitz.open(pdf_path)
        print(f"成功打开 PDF，共 {len(doc)} 页")
        
        # 测试第一页
        if len(doc) > 0:
            page = doc[0]
            print(f"第一页尺寸: 宽={page.rect.width}, 高={page.rect.height}")
            
            # 提取文本块
            text_dict = page.get_text("dict")
            blocks = text_dict.get("blocks", [])
            print(f"第一页包含 {len(blocks)} 个文本块")
            
            # 测试第一个文本块
            if blocks:
                first_block = blocks[0]
                if first_block["type"] == 0:  # 文本块
                    print("第一个文本块:")
                    print(f"  坐标: {first_block['bbox']}")
                    
                    # 提取文本内容
                    text_lines = []
                    for line in first_block.get("lines", []):
                        for span in line.get("spans", []):
                            text_lines.append(span.get("text", ""))
                    text = "".join(text_lines).strip()
                    print(f"  内容: {text[:100]}...")
        
        doc.close()
        print("测试成功！")
        return True
    
    except Exception as e:
        print(f"测试失败: {e}")
        return False

if __name__ == "__main__":
    test_pdf_parser()
