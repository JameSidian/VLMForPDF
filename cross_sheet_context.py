#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json
import re
from pathlib import Path
from typing import Dict, List, Any, Optional, Set
from dataclasses import dataclass

@dataclass
class SheetContext:
    sheet_no: str
    title: str
    sheet_type: str  # "loads", "plan", "elevation", "detail", "notes"
    references_to: Set[str]  # sheets this references
    referenced_by: Set[str]  # sheets that reference this
    key_content: Dict[str, Any]  # extracted key info for context

@dataclass
class DocumentContext:
    project_info: Dict[str, Any]
    building_loads: Dict[str, Any]
    material_properties: Dict[str, Any]
    design_criteria: Dict[str, Any]
    sheet_hierarchy: Dict[str, List[str]]  # type -> sheet_nos

class CrossSheetContextProcessor:
    """Processes multiple sheet JSONs to build document-wide context."""
    
    def __init__(self):
        self.sheets: Dict[str, SheetContext] = {}
        self.callout_patterns = [
            r'(\d+)/(S\d+\.\d+)',  # "1/S1.0" 
            r'(S\d+\.\d+)',        # "S1.0"
            r'SEE\s+(SHEET\s+)?(\w+)',  # "SEE SHEET A1"
            r'TYP\.\s*(\w+)',      # "TYP. S1"
            r'DETAIL\s+(\w+)',     # "DETAIL 2"
        ]
    
    def analyze_sheet_json(self, json_path: str) -> SheetContext:
        """Extract context info from individual sheet JSON."""
        with open(json_path, 'r') as f:
            data = json.load(f)
        
        # Extract sheet identification
        sheet_info = data.get('document', {}).get('title_block', {})
        sheet_no = sheet_info.get('sheet_no', 'UNKNOWN')
        title = sheet_info.get('sheet_title', '')
        
        # Classify sheet type based on title and content
        sheet_type = self._classify_sheet_type(title, data)
        
        # Find all references this sheet makes
        references_to = self._extract_references(data)
        
        # Extract key content for context sharing
        key_content = self._extract_key_content(data, sheet_type)
        
        return SheetContext(
            sheet_no=sheet_no,
            title=title,
            sheet_type=sheet_type,
            references_to=references_to,
            referenced_by=set(),
            key_content=key_content
        )
    
    def _classify_sheet_type(self, title: str, data: Dict) -> str:
        """Classify sheet based on title and content."""
        title_lower = title.lower()
        
        if any(word in title_lower for word in ['load', 'loads', 'force']):
            return 'loads'
        elif any(word in title_lower for word in ['plan', 'floor']):
            return 'plan'
        elif any(word in title_lower for word in ['elevation', 'section']):
            return 'elevation'
        elif any(word in title_lower for word in ['detail', 'typical']):
            return 'detail'
        elif any(word in title_lower for word in ['note', 'general', 'specification']):
            return 'notes'
        else:
            # Classify based on content
            if data.get('plan', {}).get('view_title'):
                return 'plan'
            elif data.get('sections_and_details'):
                return 'detail'
            else:
                return 'general'
    
    def _extract_references(self, data: Dict) -> Set[str]:
        """Extract all sheet references from JSON data."""
        references = set()
        
        # Check callouts
        for callout in data.get('callouts', []):
            raw = callout.get('raw', '')
            if raw:
                references.update(self._find_sheet_refs(raw))
        
        # Check section callouts
        section_callouts = data.get('references', {}).get('section_callouts', [])
        for callout in section_callouts:
            references.update(self._find_sheet_refs(callout))
        
        # Check plan segments
        plan = data.get('plan', {})
        for segment in plan.get('segments', []):
            for callout in segment.get('callouts', []):
                references.update(self._find_sheet_refs(callout))
        
        # Check rebar references
        sections = data.get('sections_and_details', [])
        for section in sections:
            rebar_ref = section.get('rebar', {}).get('by_reference', '')
            if rebar_ref:
                references.update(self._find_sheet_refs(rebar_ref))
        
        return references
    
    def _find_sheet_refs(self, text: str) -> Set[str]:
        """Find sheet references in text using patterns."""
        refs = set()
        for pattern in self.callout_patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            for match in matches:
                if isinstance(match, tuple):
                    # Take the last non-empty group
                    ref = next((g for g in reversed(match) if g), '')
                else:
                    ref = match
                if ref:
                    refs.add(ref.upper())
        return refs
    
    def _extract_key_content(self, data: Dict, sheet_type: str) -> Dict[str, Any]:
        """Extract key content based on sheet type."""
        key_content = {}
        
        if sheet_type == 'loads':
            # Extract building loads, load combinations
            key_content['loads'] = {
                'building_loads': data.get('building_loads', {}),
                'load_combinations': data.get('load_combinations', {}),
                'load_factors': data.get('load_factors', {})
            }
        
        elif sheet_type == 'notes':
            # Extract general notes, material properties
            key_content['notes'] = {
                'general_notes': data.get('general_notes', {}),
                'material_properties': data.get('tables', {}).get('concrete_design_properties', []),
                'design_criteria': data.get('design_criteria', {})
            }
        
        elif sheet_type in ['plan', 'elevation']:
            # Extract geometry, key dimensions
            key_content['geometry'] = {
                'plan': data.get('plan', {}),
                'key_dimensions': [d for d in data.get('dimensions', []) if d.get('value')]
            }
        
        elif sheet_type == 'detail':
            # Extract detail geometry and reinforcement
            key_content['details'] = {
                'sections_and_details': data.get('sections_and_details', []),
                'typical_sections': [s for s in data.get('sections_and_details', []) 
                                   if 'typical' in s.get('title', '').lower()]
            }
        
        return key_content
    
    def process_document(self, json_dir: str) -> DocumentContext:
        """Process all sheet JSONs in directory to build document context."""
        json_path = Path(json_dir)
        
        # Analyze all sheets
        for json_file in json_path.glob("*_page_*.json"):
            sheet_context = self.analyze_sheet_json(str(json_file))
            self.sheets[sheet_context.sheet_no] = sheet_context
        
        # Build reverse references
        for sheet in self.sheets.values():
            for ref in sheet.references_to:
                if ref in self.sheets:
                    self.sheets[ref].referenced_by.add(sheet.sheet_no)
        
        # Build document-level context
        return self._build_document_context()
    
    def _build_document_context(self) -> DocumentContext:
        """Build document-wide context from all sheets."""
        project_info = {}
        building_loads = {}
        material_properties = {}
        design_criteria = {}
        sheet_hierarchy = {
            'loads': [],
            'plan': [],
            'elevation': [],
            'detail': [],
            'notes': [],
            'general': []
        }
        
        for sheet in self.sheets.values():
            sheet_hierarchy[sheet.sheet_type].append(sheet.sheet_no)
            
            # Aggregate key content
            if 'loads' in sheet.key_content:
                building_loads.update(sheet.key_content['loads'])
            
            if 'notes' in sheet.key_content:
                notes_content = sheet.key_content['notes']
                material_properties.update(notes_content.get('material_properties', {}))
                design_criteria.update(notes_content.get('design_criteria', {}))
        
        return DocumentContext(
            project_info=project_info,
            building_loads=building_loads,
            material_properties=material_properties,
            design_criteria=design_criteria,
            sheet_hierarchy=sheet_hierarchy
        )
    
    def generate_context_for_sheet(self, sheet_no: str, doc_context: DocumentContext) -> Dict[str, Any]:
        """Generate context information to inject into sheet processing."""
        if sheet_no not in self.sheets:
            return {}
        
        sheet = self.sheets[sheet_no]
        context = {
            'document_context': {
                'building_loads': doc_context.building_loads,
                'material_properties': doc_context.material_properties,
                'design_criteria': doc_context.design_criteria
            },
            'sheet_relationships': {
                'references_to': list(sheet.references_to),
                'referenced_by': list(sheet.referenced_by),
                'related_sheets': self._find_related_sheets(sheet, doc_context)
            }
        }
        
        return context
    
    def _find_related_sheets(self, sheet: SheetContext, doc_context: DocumentContext) -> List[str]:
        """Find sheets related to this one by type or reference."""
        related = set()
        
        # Add sheets of same type
        related.update(doc_context.sheet_hierarchy.get(sheet.sheet_type, []))
        
        # Add sheets this references
        related.update(sheet.references_to)
        
        # Add sheets that reference this
        related.update(sheet.referenced_by)
        
        # Remove self
        related.discard(sheet.sheet_no)
        
        return list(related)

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) != 2:
        print("Usage: python cross_sheet_context.py <output_directory>")
        sys.exit(1)
    
    processor = CrossSheetContextProcessor()
    doc_context = processor.process_document(sys.argv[1])
    
    # Print summary
    print("Document Context Summary:")
    print(f"Sheet Types: {doc_context.sheet_hierarchy}")
    print(f"Building Loads: {len(doc_context.building_loads)} items")
    print(f"Material Properties: {len(doc_context.material_properties)} items")
    
    # Save enhanced cross-sheet index
    output_path = Path(sys.argv[1]) / "enhanced_cross_sheet_index.json"
    with open(output_path, 'w') as f:
        context_data = {
            'document_context': {
                'project_info': doc_context.project_info,
                'building_loads': doc_context.building_loads,
                'material_properties': doc_context.material_properties,
                'design_criteria': doc_context.design_criteria,
                'sheet_hierarchy': doc_context.sheet_hierarchy
            },
            'sheet_relationships': {
                sheet_no: {
                    'type': sheet.sheet_type,
                    'title': sheet.title,
                    'references_to': list(sheet.references_to),
                    'referenced_by': list(sheet.referenced_by)
                }
                for sheet_no, sheet in processor.sheets.items()
            }
        }
        json.dump(context_data, f, indent=2)
    
    print(f"Enhanced cross-sheet index saved to: {output_path}")